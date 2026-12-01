import unittest

import torch

from sglang.kernels.ops.quantization.fp8_kernel import block_quant_fp8, fp8_max
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestBlockFp8Torch(CustomTestCase):
    def test_blocks_and_tail_with_strided_input(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for n, k in ((32, 64), (33, 65), (1, 1)):
                with self.subTest(dtype=dtype, shape=(n, k)):
                    x = torch.arange(n * k, dtype=torch.float32).reshape(k, n).T
                    x = ((x % 31) - 15).to(dtype)
                    original = x.clone()
                    quantized, scales = block_quant_fp8(x, (32, 32))
                    for row in range(0, n, 32):
                        for col in range(0, k, 32):
                            block = x[row : row + 32, col : col + 32].float()
                            scale = block.abs().amax().clamp(min=1e-10) / fp8_max
                            expected = (block / scale).clamp(-fp8_max, fp8_max)
                            expected = expected.to(quantized.dtype)
                            actual = quantized[row : row + 32, col : col + 32]
                            self.assertTrue(
                                torch.equal(actual.float(), expected.float())
                            )
                            self.assertEqual(scales[row // 32, col // 32], scale)
                    self.assertTrue(torch.equal(x, original))
                    self.assertTrue(quantized.is_contiguous())


if __name__ == "__main__":
    unittest.main()
