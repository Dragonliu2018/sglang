import unittest

import numpy as np
import pybase64

from sglang.srt.state_capturer.utils import decode_base64_int32
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBase64StateExtraction(CustomTestCase):
    def test_extracts_int32_payload_without_intermediate_bytes(self):
        expected = np.array([0, -1, 2**30, -(2**30)], dtype=np.int32)
        encoded = pybase64.b64encode(expected.tobytes()).decode("ascii")
        actual = decode_base64_int32(encoded)
        self.assertTrue(np.array_equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
