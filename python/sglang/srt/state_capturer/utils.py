import numpy as np
import pybase64


def decode_base64_int32(encoded: str) -> np.ndarray:
    """Decode an int32 payload without first copying the base64 string."""
    return np.frombuffer(pybase64.b64decode(encoded), dtype=np.int32)
