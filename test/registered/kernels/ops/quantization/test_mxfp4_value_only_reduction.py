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


class _QuantizedData(MXFP4QuantizeUtil):
    def __init__(self, original_shape, original_dtype, quantized_data):
        self.original_shape = original_shape
        self.original_dtype = original_dtype
        self.quantized_data = quantized_data


def test_mxfp4_quantize_uses_value_only_amax(monkeypatch: pytest.MonkeyPatch):
    values = torch.linspace(-12.0, 9.0, 64, dtype=torch.float32).reshape(2, 32)
    expected = (
        torch.ceil(torch.log2(values.abs().amax(dim=-1, keepdim=True) / 6.0))
        .clamp_min(-127)
        .add(127)
        .to(torch.uint8)
    )

    def fail_max(*args, **kwargs):
        raise AssertionError("MXFP4 quantization must not request max indices")

    monkeypatch.setattr(torch.Tensor, "max", fail_max)
    quantized, scales = _QuantizedData.quantize(values, block_size=32)

    assert quantized.quantized_data.shape == (2, 16)
    torch.testing.assert_close(scales, expected)
