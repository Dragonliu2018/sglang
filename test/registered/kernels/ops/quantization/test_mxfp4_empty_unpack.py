import importlib.util
from pathlib import Path

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

_MODULE_PATH = (
    Path(__file__).parents[5] / "python/sglang/srt/layers/quantization/mxfp4_tensor.py"
)
_SPEC = importlib.util.spec_from_file_location("mxfp4_tensor_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
MXFP4QuantizeUtil = _MODULE.MXFP4QuantizeUtil

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_mxfp4_dequantize_fully_writes_uninitialized_unpack(
    monkeypatch: pytest.MonkeyPatch,
):
    packed = torch.tensor([[0x10, 0x32, 0x54, 0x76] * 4], dtype=torch.uint8)
    scales = torch.full((1, 1), 127, dtype=torch.uint8)

    def fail_zeros(*args, **kwargs):
        raise AssertionError(
            "unpack output is fully overwritten and must not be zeroed"
        )

    monkeypatch.setattr(torch, "zeros", fail_zeros)
    output = MXFP4QuantizeUtil.dequantize(
        packed, torch.float32, scales, block_sizes=(32,)
    )

    expected = torch.tensor(
        [[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 4],
        dtype=torch.float32,
    )
    torch.testing.assert_close(output, expected)
