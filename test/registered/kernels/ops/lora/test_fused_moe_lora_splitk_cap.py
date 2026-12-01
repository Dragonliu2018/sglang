from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.lora.moe import fused_moe_lora_kernel as kernels
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeKernel:
    def __init__(self):
        self.grid_size = None
        self.split_k = None

    def __getitem__(self, grid):
        self.grid_size = grid(
            {"BLOCK_SIZE_M": 4, "BLOCK_SIZE_N": 4, "BLOCK_SIZE_K": 32}
        )[0]

        def launch(*args, **kwargs):
            del args
            self.split_k = kwargs["SPLIT_K"]

        return launch


def test_shrink_caps_split_k_to_available_k_tiles():
    fake_kernel = _FakeKernel()
    indices = torch.zeros((1, 8), dtype=torch.int32)
    with (
        mock.patch.object(kernels, "_fused_moe_lora_kernel", fake_kernel),
        mock.patch.object(
            kernels,
            "current_arch",
            return_value=SimpleNamespace(supports_pdl=False),
        ),
    ):
        kernels._fused_moe_lora_shrink(
            a_intermediate_cache1=torch.empty(1, 1, 1, 4),
            qcurr_hidden_states=torch.empty(1, 40),
            lora_a_stacked=[torch.empty(1, 1, 4, 40)],
            topk_weights=torch.ones(1, 1),
            sorted_token_ids=indices,
            expert_ids=indices,
            num_tokens_post_padded=torch.ones(1, dtype=torch.int32),
            top_k_num=1,
            lora_ids=torch.zeros(1, dtype=torch.int32),
            adapter_enabled=torch.ones(1, dtype=torch.int32),
            device=torch.device("cpu"),
            N=4,
            M=1,
            EM=8,
            K=40,
            num_tokens=1,
            num_experts=1,
            num_slices=1,
            block_size_m=4,
            block_size_n=4,
            block_size_k=32,
            group_size_m=1,
            num_warps=1,
            num_stages=1,
            split_k=8,
        )

    assert fake_kernel.split_k == 2
    assert fake_kernel.grid_size == 4
