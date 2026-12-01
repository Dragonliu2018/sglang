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


def test_mxfp4_pack_does_not_clone_input_half(monkeypatch: pytest.MonkeyPatch):
    values = torch.tensor(
        [[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 4],
        dtype=torch.float32,
    )

    def fail_clone(*args, **kwargs):
        raise AssertionError("packing must use the shift result as fresh storage")

    monkeypatch.setattr(torch.Tensor, "clone", fail_clone)
    quantized, scales = _QuantizedData.quantize(values, block_size=32)

    expected_nibbles = torch.tensor([8, 1, 2, 3, 4, 5, 6, 7], dtype=torch.uint8).repeat(
        4
    )
    expected = expected_nibbles[0::2] | (expected_nibbles[1::2] << 4)
    torch.testing.assert_close(quantized.quantized_data[0], expected)
    torch.testing.assert_close(scales, torch.tensor([[127]], dtype=torch.uint8))
