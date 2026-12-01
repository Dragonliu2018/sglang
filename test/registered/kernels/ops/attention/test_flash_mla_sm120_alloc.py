import os
import subprocess
import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ALLOCATION_CHECK = r"""
from unittest import mock

import torch
import triton

triton.autotune = lambda *args, **kwargs: lambda fn: fn
from sglang.kernels.ops.attention import flash_mla_sm120_triton


class FillKernel:
    def __getitem__(self, grid):
        assert grid == (2, 3)

        def launch(*args, **kwargs):
            del kwargs
            args[6].fill_(7)
            args[7].fill_(11)

        return launch


q = torch.empty((2, 1, 3, 512), dtype=torch.bfloat16)
cache = torch.empty((1, 1, 1, 584), dtype=torch.uint8)
indices = torch.zeros((2, 1), dtype=torch.int32)
with (
    mock.patch.object(flash_mla_sm120_triton, "_tiled_sparse_decode_kernel", FillKernel()),
    mock.patch.object(torch, "zeros", side_effect=AssertionError("unexpected zero fill")),
    mock.patch.object(torch, "full", side_effect=AssertionError("unexpected full fill")),
):
    out, lse = flash_mla_sm120_triton._run_triton_sparse_decode(
        q, cache, indices, None, 1.0
    )

assert out.shape == (2, 1, 3, 512)
assert lse.shape == (2, 1, 3)
assert torch.all(out == 7)
assert torch.all(lse == 11)
"""


def test_sparse_decode_output_does_not_require_initialization():
    result = subprocess.run(
        [sys.executable, "-c", _ALLOCATION_CHECK],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
