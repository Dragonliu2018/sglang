import importlib.util
from pathlib import Path

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

_MODULE_PATH = (
    Path(__file__).parents[5] / "python/sglang/srt/layers/quantization/kvfp4_tensor.py"
)
_SPEC = importlib.util.spec_from_file_location("kvfp4_tensor_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
E2M1_MAX = _MODULE.E2M1_MAX
FP4MXBlock16KVQuantizeUtil = _MODULE.FP4MXBlock16KVQuantizeUtil

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def test_kvfp4_quantize_uses_value_only_amax(monkeypatch: pytest.MonkeyPatch):
    values = torch.linspace(-12.0, 9.0, 64, dtype=torch.float32).reshape(2, 2, 16)
    expected = (
        torch.ceil(
            torch.log2(
                (values.reshape(2, 2, 16).abs().amax(dim=-1) / E2M1_MAX).clamp_min(
                    1e-10
                )
            )
        )
        .add(127)
        .to(torch.uint8)
    )

    def fail_max(*args, **kwargs):
        raise AssertionError("KVFP4 quantization must not request max indices")

    monkeypatch.setattr(torch.Tensor, "max", fail_max)
    eager_quantize = (
        FP4MXBlock16KVQuantizeUtil.batched_quantize._torchdynamo_orig_callable
    )
    packed, scales = eager_quantize(values)

    assert packed.shape == (2, 2, 8)
    torch.testing.assert_close(scales, expected)
