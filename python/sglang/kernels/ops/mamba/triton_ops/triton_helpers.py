import triton
import triton.language as tl


@triton.jit
def fast_exp(x):
    """Compute exp through Triton's fast base-2 exponential instruction."""
    return tl.exp2(x * 1.4426950408889634)
