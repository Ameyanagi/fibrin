import unittest

import numpy as np
import stereo


class StereoTests(unittest.TestCase):
    def test_precision_and_storage(self):
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype):
                x = np.array([[0.5, -0.25]], dtype=dtype)
                stereo.gain(x, 2.0)
                np.testing.assert_array_equal(x, [[1.0, -0.5]])
                y = stereo.gain_into(x, 0.5)
                self.assertEqual(y.dtype, x.dtype)
                self.assertIs(stereo.gain_into(x, 0.25, out=y), y)
                np.testing.assert_array_equal(y, [[0.25, -0.125]])

    def test_bad_input_stays_intact(self):
        integers = np.array([[10, -10]], dtype=np.int16)
        with self.assertRaises(TypeError):
            stereo.gain(integers, 0.25)
        np.testing.assert_array_equal(integers, [[10, -10]])
        with self.assertRaises(ValueError):
            stereo.gain(np.zeros((32, 1), dtype=np.float32), 0.25)
