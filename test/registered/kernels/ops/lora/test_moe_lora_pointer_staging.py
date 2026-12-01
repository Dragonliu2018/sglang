import unittest
from unittest import mock

import torch

from sglang.kernels.ops.lora.moe import fused_moe_lora_kernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestMoeLoraPointerStaging(CustomTestCase):
    def setUp(self):
        fused_moe_lora_kernel._LORA_PTR_DICT.clear()

    def tearDown(self):
        fused_moe_lora_kernel._LORA_PTR_DICT.clear()

    def test_stages_pointer_list_once(self):
        weights = [torch.empty(3), torch.empty(5)]
        expected_ptrs = [weight.data_ptr() for weight in weights]
        staged = torch.tensor(expected_ptrs, dtype=torch.uint64)

        with mock.patch.object(
            fused_moe_lora_kernel, "async_h2d", return_value=staged
        ) as async_copy:
            first = fused_moe_lora_kernel._get_ptr(weights, torch.device("cpu"))
            second = fused_moe_lora_kernel._get_ptr(weights, torch.device("cpu"))

        self.assertIs(first, staged)
        self.assertIs(second, first)
        async_copy.assert_called_once_with(
            expected_ptrs, dtype=torch.uint64, device=torch.device("cpu")
        )


if __name__ == "__main__":
    unittest.main()
