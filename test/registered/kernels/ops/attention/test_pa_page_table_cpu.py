import os
import subprocess
import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_INTERPRETER_CHECK = r"""
import torch

from sglang.kernels.ops.attention.pa_page_table import _build_pa_page_table

req_to_token = torch.arange(3 * 12, dtype=torch.int32).view(3, 12)
req_pool_indices = torch.tensor([2, 0], dtype=torch.int32)
seq_lens = torch.tensor([10, 7], dtype=torch.int32)
prefill_lens = torch.tensor([2, 0, 3], dtype=torch.int32)

page_table, kv_lens = _build_pa_page_table(
    req_to_token,
    req_pool_indices,
    seq_lens,
    prefill_lens,
    window_size=4,
    bs=2,
    pa_max_len=8,
    device=torch.device("cpu"),
)
expected = torch.tensor(
    [[24, 25, 26, 30, 31, 32, 33, 0], [0, 1, 3, 4, 5, 6, 0, 0]],
    dtype=torch.int32,
)
assert torch.equal(page_table, expected)
assert torch.equal(kv_lens, torch.tensor([7, 6], dtype=torch.int32))

# Caller-owned graph buffers retain their unused tail, as before.
existing = torch.full((2, 8), -9, dtype=torch.int32)
page_table, _ = _build_pa_page_table(
    req_to_token,
    req_pool_indices,
    seq_lens,
    prefill_lens,
    window_size=4,
    bs=2,
    pa_max_len=8,
    device=torch.device("cpu"),
    dst_page_table=existing,
)
assert torch.equal(page_table[0, 7:], torch.tensor([-9], dtype=torch.int32))
assert torch.equal(page_table[1, 6:], torch.tensor([-9, -9], dtype=torch.int32))
"""


def test_page_table_initialization_is_fused_with_build_kernel():
    result = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_CHECK],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
