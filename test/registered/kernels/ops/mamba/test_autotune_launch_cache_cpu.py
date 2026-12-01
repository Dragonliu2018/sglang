from unittest import mock

import torch
import triton

from sglang.test.ci.ci_register import register_cpu_ci

with mock.patch.object(
    triton, "autotune", lambda *args, **kwargs: lambda function: function
):
    from sglang.kernels.ops.mamba.triton_ops import autotune

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Config:
    pre_hook = None

    def all_kwargs(self):
        return {"BLOCK": 64}


class _Launcher:
    def __init__(self, owner, tuned):
        self.owner = owner
        self.tuned = tuned

    def __getitem__(self, grid):
        del grid

        def launch(*args, **kwargs):
            del args
            if self.tuned:
                self.owner.autotune_calls += 1
                self.owner.best_config = _Config()
            else:
                assert kwargs.pop("BLOCK") == 64
                self.owner.direct_calls += 1

        return launch


class _Kernel:
    arg_names = ["x", "width"]
    keys = ["width"]

    def __init__(self):
        self.autotune_calls = 0
        self.direct_calls = 0
        self.fn = _Launcher(self, tuned=False)

    def __getitem__(self, grid):
        return _Launcher(self, tuned=True)[grid]


def test_launch_autotuned_bypasses_repeated_autotuner_key_work():
    autotune._autotuned_configs.clear()
    kernel = _Kernel()
    tensor = torch.empty(4)

    autotune.launch_autotuned(kernel, (1,), tensor, 128)
    autotune.launch_autotuned(kernel, (1,), tensor, 128)
    autotune.launch_autotuned(kernel, (1,), tensor, 256)

    assert kernel.autotune_calls == 2
    assert kernel.direct_calls == 1
