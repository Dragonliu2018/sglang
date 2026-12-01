import os
import subprocess
import sys

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_INTERPRETER_CHECK = r"""
import importlib.util
import torch
import triton
import triton.language as tl

spec = importlib.util.spec_from_file_location(
    "mamba_triton_helpers",
    "python/sglang/kernels/ops/mamba/triton_ops/triton_helpers.py",
)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)
fast_exp = helpers.fast_exp


@triton.jit
def exp_kernel(x, y, n: tl.constexpr):
    offsets = tl.arange(0, n)
    tl.store(y + offsets, fast_exp(tl.load(x + offsets)))


x = torch.linspace(-10.0, 10.0, 64)
y = torch.empty_like(x)
exp_kernel[(1,)](x, y, n=x.numel())
torch.testing.assert_close(y, torch.exp(x), rtol=2e-6, atol=2e-6)
"""


def test_mamba_fast_exp_in_triton_interpreter():
    result = subprocess.run(
        [sys.executable, "-c", _INTERPRETER_CHECK],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
