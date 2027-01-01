import inspect
import unittest

import hello


class NativeTests(unittest.TestCase):
    def test_greeting(self):
        self.assertFalse(hasattr(hello, "run"))
        self.assertEqual(hello.greet(), "Hello, world!")
        self.assertEqual(hello.greet(name="世界"), "Hello, 世界!")
        self.assertEqual(str(inspect.signature(hello.greet)), "(name='world')")

    def test_add(self):
        self.assertEqual(hello.add(a=19, b=23), 42)
        with self.assertRaises(OverflowError):
            hello.add(2**63 - 1, 1)

    def test_counter(self):
        c = hello.Counter(40)
        self.assertEqual(c.increment(by=2), 42)
        c.value = -1
        self.assertEqual(c.increment(), 0)
