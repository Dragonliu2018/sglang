import torch


def normalize_gdn_output(core_attn_out, gate, norm):
    """Apply the per-head output norm without flattening the common layout."""
    if core_attn_out.shape == gate.shape:
        return norm(core_attn_out, gate)

    output_shape = gate.shape
    core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
    gate = gate.reshape(-1, gate.shape[-1])
    padded = torch.zeros_like(gate)
    padded[: core_attn_out.shape[0]] = core_attn_out
    return norm(padded, gate).reshape(output_shape)
