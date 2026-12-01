import os
import subprocess
import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_INTERPRETER_CHECK = r"""
import torch

from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd

for dtype in (torch.float32, torch.bfloat16):
    for shape in ((3, 17), (2, 4, 128), (1, 3, 513)):
        generator = torch.Generator().manual_seed(sum(shape))
        x = torch.randn(shape, dtype=dtype, generator=generator)
        actual = l2norm_fwd(x)
        expected = x.float() * torch.rsqrt(
            x.float().square().sum(dim=-1, keepdim=True) + 1e-6
        )
        torch.testing.assert_close(
            actual.float(), expected, rtol=4e-3, atol=4e-3
        )
"""


def test_fla_l2norm_rsqrt_in_triton_interpreter():
    result = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_CHECK],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
