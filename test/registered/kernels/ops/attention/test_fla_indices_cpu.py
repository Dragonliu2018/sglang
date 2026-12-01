import unittest

import torch

from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestFlaChunkIndices(CustomTestCase):
    def test_dtype_and_partial_chunks(self):
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                cu_seqlens = torch.tensor([0, 1, 65, 65, 194], dtype=dtype)
                actual = prepare_chunk_indices(cu_seqlens, 64)
                expected = torch.tensor(
                    [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]],
                    dtype=dtype,
                )
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(actual.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
