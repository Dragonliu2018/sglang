import unittest

import torch

from sglang.kernels.ops.quantization.awq_triton import awq_dequantize_decomposition
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestAwqDecomposition(CustomTestCase):
    def test_signed_packing_and_group_scales(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for group_size in (1, 32, 64):
                with self.subTest(dtype=dtype, group_size=group_size):
                    # Distinct nibbles, including a set sign bit, expose order errors.
                    packed = torch.tensor([0x76543210, -0x01234568], dtype=torch.int32)
                    weight = packed.expand(64, 2)
                    zeros = torch.full(
                        (64 // group_size, 2), 0x11111111, dtype=torch.int32
                    )
                    scales = torch.arange(1, 17, dtype=dtype).expand(
                        64 // group_size, 16
                    )
                    actual = awq_dequantize_decomposition(weight, scales, zeros)
                    unpacked = [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15]
                    expected = (torch.tensor(unpacked, dtype=dtype) - 1) * scales[0]
                    self.assertTrue(torch.equal(actual, expected.expand(64, 16)))


if __name__ == "__main__":
    unittest.main()
