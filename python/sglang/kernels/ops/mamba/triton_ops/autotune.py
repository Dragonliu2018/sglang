from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import triton

from sglang.kernels.ops.attention.fla.utils import autotune_cache_kwargs

__all__ = ["autotune_cache_kwargs", "launch_autotuned", "prune_oversized_tiles"]

_autotuned_configs: dict[tuple, Any] = {}


def launch_autotuned(kernel: Any, grid: Any, *args, **kwargs) -> None:
    """Launch an autotuned kernel directly once its config is known.

    Triton's ``Autotuner.run`` reconstructs its argument and dtype cache key on
    every invocation. Mamba prefill launches several already-tuned kernels per
    layer, so retain the selected config and bypass that repeated Python work.
    """
    named_args = dict(zip(kernel.arg_names, args))
    named_args.update(kwargs)
    key = (
        kernel,
        *(named_args[name] for name in kernel.keys if name in named_args),
        *(
            getattr(named_args[name], "dtype", None)
            for name in kernel.arg_names
            if name in named_args
        ),
    )
    config = _autotuned_configs.get(key)
    if config is None:
        kernel[grid](*args, **kwargs)
        if kernel.best_config.pre_hook is None:
            _autotuned_configs[key] = kernel.best_config
        return
    kernel.fn[grid](*args, **kwargs, **config.all_kwargs())


def _tile_footprint(config: triton.Config) -> tuple[int, int, int]:
    footprint = 1
    for block in config.kwargs.values():
        footprint *= block
    return footprint, config.num_stages, config.num_warps


def prune_oversized_tiles(
    tiled_dims: Mapping[str, Sequence[str]],
) -> Callable[..., list[triton.Config]]:
    """Build an `early_config_prune` that drops tiles wider than what they cover.

    A block larger than the dimension it tiles computes a fully masked remainder
    for the same grid, so it is dominated; `tiled_dims` maps each BLOCK_SIZE_* to
    the kernel arguments it strides over, and a block is capped by the smallest.
    """

    def early_config_prune(configs, named_args, **kwargs):
        # Triton splits the launch into positional args and kwargs; a dimension
        # can arrive through either.
        args = {**kwargs, **named_args}
        caps = {}
        for block, dims in tiled_dims.items():
            cap = triton.next_power_of_2(min(args[dim] for dim in dims))
            caps[block] = max(cap, min(c.kwargs[block] for c in configs))
        keep = [
            config
            for config in configs
            if all(config.kwargs[block] <= cap for block, cap in caps.items())
        ]
        return keep or [min(configs, key=_tile_footprint)]

    return early_config_prune
