import unittest

import torch

from sglang.kernels.ops.grammar.bitmask_ops import _prepare_indices
from sglang.kernels.ops.grammar.token_filter_ops import (
    _cached_token_id_tensors,
    _get_cached_token_ids_tensor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGrammarIndexStaging(CustomTestCase):
    def tearDown(self):
        _cached_token_id_tensors.clear()

    def test_token_ids_are_staged_as_int32_and_cached(self):
        token_ids = [0, 31, 32, 2**20]
        first = _get_cached_token_ids_tensor(token_ids, torch.device("cpu"))
        second = _get_cached_token_ids_tensor(token_ids, torch.device("cpu"))
        self.assertEqual(first.dtype, torch.int32)
        self.assertEqual(first.tolist(), token_ids)
        self.assertIs(second, first)

    def test_row_indices_from_list_and_tensor(self):
        expected = torch.tensor([3, 1, 4], dtype=torch.int32)
        from_list = _prepare_indices([3, 1, 4], torch.device("cpu"))
        from_tensor = _prepare_indices(
            torch.tensor([3, 1, 4], dtype=torch.int64), torch.device("cpu")
        )
        self.assertTrue(torch.equal(from_list, expected))
        self.assertTrue(torch.equal(from_tensor, expected))


if __name__ == "__main__":
    unittest.main()
