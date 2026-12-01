"""CPU coverage of the Torch block-FP8 weight expansion used at model load."""

import unittest

import torch

from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
    dequant_block_fp8_weight_to_bf16,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBlockFp8Dequant(CustomTestCase):
    def test_block_boundaries_and_strided_weights(self):
        # Different adjacent scales expose accidental broadcasting across blocks.
        for n, k in ((0, 32), (1, 32), (31, 64), (33, 64), (33, 65)):
            with self.subTest(n=n, k=k):
                weight = torch.arange(n * k).reshape(k, n).t().remainder(16)
                weight = weight.to(torch.float8_e4m3fn)
                scale = torch.arange(((n + 31) // 32) * ((k + 31) // 32))
                scale = torch.exp2(
                    scale.float().reshape((n + 31) // 32, (k + 31) // 32)
                )
                expected = torch.empty((n, k), dtype=torch.bfloat16)
                for row in range(n):
                    for col in range(k):
                        expected[row, col] = (
                            weight[row, col].float() * scale[row // 32, col // 32]
                        )
                actual = dequant_block_fp8_weight_to_bf16(weight, scale, (32, 32))
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
