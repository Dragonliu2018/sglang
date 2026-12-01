from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.lora.moe import fused_moe_lora_kernel as kernels
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeKernel:
    def __getitem__(self, grid):
        del grid

        def launch(*args, **kwargs):
            output = args[2]
            assert output.shape == (2, 3, 8)
            assert kwargs["slice_c_size"] == 4
            output.add_(2)

        return launch


def test_expand_writes_directly_into_requested_output_slice():
    output = torch.ones(2, 3, 12)
    intermediate = torch.empty(2, 2, 3, 4)
    weights = [torch.empty(1, 1, 4, 4), torch.empty(1, 1, 4, 4)]
    indices = torch.zeros((1, 1), dtype=torch.int32)

    with (
        mock.patch.object(kernels, "_fused_moe_lora_kernel", _FakeKernel()),
        mock.patch.object(
            kernels,
            "current_arch",
            return_value=SimpleNamespace(supports_pdl=False),
        ),
    ):
        kernels._fused_moe_lora_expand(
            output=output,
            a_intermediate_cache1=intermediate,
            lora_b_stacked=weights,
            topk_weights=torch.empty(2, 3),
            sorted_token_ids=indices,
            expert_ids=indices,
            num_tokens_post_padded=torch.zeros(1, dtype=torch.int32),
            top_k_num=3,
            lora_ids=torch.zeros(1, dtype=torch.int32),
            adapter_enabled=torch.ones(1, dtype=torch.int32),
            device=torch.device("cpu"),
            N=4,
            M=2,
            EM=1,
            K=4,
            num_tokens=6,
            num_experts=1,
            num_slices=2,
            max_lora_rank=4,
            w1_output_dim_size=4,
            block_size_m=4,
            block_size_n=4,
            block_size_k=4,
            group_size_m=1,
            num_warps=1,
            num_stages=1,
            split_k=1,
            offset=2,
        )

    torch.testing.assert_close(output[:, :, 2:10], torch.full((2, 3, 8), 3.0))
    torch.testing.assert_close(output[:, :, :2], torch.ones(2, 3, 2))
    torch.testing.assert_close(output[:, :, 10:], torch.ones(2, 3, 2))
