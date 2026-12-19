import unittest

from throughput import rates


class CounterTests(unittest.TestCase):
    def test_completion_and_live_output(self):
        # 100 live tokens finish, 50 appear on another stream.
        rows = [(0, 0, 100, 0, 0, 0), (10, 100, 50, 900, 600, 0.5)]
        self.assertEqual(rates(rows), (10, 5, 600))

    def test_missing_interval_and_restart(self):
        rows = [(0, 100, 0, 400, 0, 2), (20, 200, 0, 500, 0, 3),
                (30, 0, 0, 0, 0, 0), (40, 0, 50, 0, 0, 0)]
        self.assertEqual(rates(rows), (10, 5, None))

    def test_transfer_between_polls(self):
        rows = [(0, 0, 100, 0, 0, 0), (10, 0, 0, 0, 0, 0),
                (20, 200, 0, 100, 0, 1)]
        self.assertEqual(rates(rows), (20, 5, 100))


if __name__ == "__main__":
    unittest.main()
