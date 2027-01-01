import unittest
from array import array

from vector_math import dot, scale_in_place, total


class VectorTests(unittest.TestCase):
    def test_scale_and_sum(self):
        data = array("d", [1, 2, 3, 4])
        scale_in_place(data)
        self.assertEqual(data.tolist(), [2, 4, 6, 8])
        self.assertEqual(dot(data, data), 120)
        self.assertEqual(total(memoryview(data)[::-2]), 12)

    def test_wrong_length(self):
        with self.assertRaisesRegex(ValueError, "different vector lengths"):
            dot(array("d", [1]), array("d", []))
