"""Correctness checks against independent sequential specifications."""
import itertools
import random
import unittest

from parallel_patterns import inclusive_scan, exclusive_scan, stable_compact, tiled_matmul


class PatternTests(unittest.TestCase):
    def test_scans_exhaustive_small_inputs(self):
        # Includes empty, negative, duplicate, singleton, and non-power-of-two inputs.
        for n in range(7):
            for values in itertools.product((-2, 0, 3), repeat=n):
                with self.subTest(values=values):
                    self.assertEqual(inclusive_scan(values),
                                     [sum(values[:i + 1]) for i in range(n)])
                    self.assertEqual(exclusive_scan(values),
                                     [sum(values[:i]) for i in range(n)])

    def test_scans_around_power_of_two_boundaries(self):
        rng = random.Random(8)
        for n in (7, 8, 9, 15, 16, 17, 31, 32, 33, 1003):
            values = [rng.randrange(-100, 101) for _ in range(n)]
            original = list(values)
            self.assertEqual(exclusive_scan(values), [sum(values[:i]) for i in range(n)])
            self.assertEqual(inclusive_scan(values), [sum(values[:i + 1]) for i in range(n)])
            self.assertEqual(values, original)

    def test_compaction_order_and_edge_cases(self):
        for n in range(7):
            for values in itertools.product((-1, 0, 2), repeat=n):
                for keep in (lambda x: True, lambda x: False, lambda x: x < 0,
                             lambda x: x % 2 == 0):
                    self.assertEqual(stable_compact(values, keep),
                                     [x for x in values if keep(x)])
        self.assertEqual(stable_compact(iter([7, 2, 9, 4, 6]), lambda x: x >= 5),
                         [7, 9, 6])

    def test_matrix_tiles_match_direct_product(self):
        rng = random.Random(8)
        for n in range(9):
            a = [[rng.randrange(-5, 6) for _ in range(n)] for _ in range(n)]
            b = [[rng.randrange(-5, 6) for _ in range(n)] for _ in range(n)]
            originals = ([row[:] for row in a], [row[:] for row in b])
            expected = [[sum(a[i][k] * b[k][j] for k in range(n))
                         for j in range(n)] for i in range(n)]
            for tile in (1, 2, 3, 5, 12):
                with self.subTest(n=n, tile=tile):
                    self.assertEqual(tiled_matmul(a, b, tile), expected)
                    self.assertEqual((a, b), originals)

    def test_matrix_rejects_invalid_shapes_and_tiles(self):
        for tile in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                tiled_matmul([[1]], [[1]], tile)
        for a, b in (([[1, 2]], [[1]]), ([[1]], []), ([[1]], [[1, 2]])):
            with self.assertRaises(ValueError):
                tiled_matmul(a, b, 2)


if __name__ == '__main__':
    unittest.main()
