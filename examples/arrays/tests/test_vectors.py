import unittest
from array import array

from vector_math import add_at, amplify_into, dot, read_matrix, scale_in_place, total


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

    def test_matrix_with_only_the_standard_library(self):
        data = array("d", range(12))
        buffer = array("d", [0] * 12)
        with (
            memoryview(data).cast("B").cast("d", (3, 4)) as x,
            memoryview(buffer).cast("B").cast("d", (3, 4)) as dest,
        ):
            add_at(x, 1, -1, 10)
            self.assertEqual(read_matrix(x[::-1], 1, 3), 17)
            self.assertIs(amplify_into(x, 2, out=dest), dest)
            self.assertEqual(dest[1, 3], 34)
            with self.assertRaises(BufferError):
                amplify_into(x, 2, out=x)
        data.append(0)
        buffer.append(0)
