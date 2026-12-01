import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci

_MODULE_PATH = (
    Path(__file__).parents[5] / "python/sglang/kernels/ops/attention/fla/gdn_output.py"
)
_SPEC = importlib.util.spec_from_file_location("gdn_output_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)
normalize_gdn_output = _MODULE.normalize_gdn_output

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _RecordingNorm:
    def __init__(self):
        self.input_shapes = []

    def __call__(self, x, z):
        self.input_shapes.append((x.shape, z.shape))
        variance = x.float().square().mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(variance + 1e-6) * F.silu(z.float())).to(
            x.dtype
        )


def test_gdn_output_norm_preserves_per_head_layout():
    core = torch.randn(3, 4, 8)
    packed_gate = torch.randn(3, 4, 2, 8)
    gate = packed_gate[:, :, 1, :]
    assert not gate.is_contiguous()
    norm = _RecordingNorm()

    output = normalize_gdn_output(core, gate, norm)
    flat_reference = _RecordingNorm()(
        core.reshape(-1, 8), gate.reshape(-1, 8)
    ).reshape_as(gate)

    assert norm.input_shapes == [((3, 4, 8), (3, 4, 8))]
    torch.testing.assert_close(output, flat_reference)


def test_gdn_output_norm_keeps_dp_padding_behavior():
    core = torch.randn(2, 4, 8)
    gate = torch.randn(3, 4, 8)
    norm = _RecordingNorm()

    output = normalize_gdn_output(core, gate, norm)

    assert norm.input_shapes == [((12, 8), (12, 8))]
    assert output.shape == gate.shape
