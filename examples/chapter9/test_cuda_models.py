"""Independent-reference tests of index, address, and tile-phase models."""
import random
import unittest
from cuda_models import launch_indices, touched_segments, model_tiled_matmul


class CudaModelTests(unittest.TestCase):
    def test_launch_coverage_and_tail(self):
        for n in (0, 1, 31, 32, 255, 256, 257, 1000, 1003):
            for threads in (1, 32, 128, 256):
                active, tail = launch_indices(n, threads)
                self.assertEqual(active, list(range(n)))
                self.assertEqual(len(set(active)), n)
                self.assertEqual((n + tail) % threads, 0)
                self.assertTrue(0 <= tail < threads)

    def test_segments_include_alignment(self):
        self.assertEqual([touched_segments(s) for s in (1, 2, 4, 8)], [4, 8, 16, 32])
        self.assertEqual(touched_segments(1, offset=1), 5)
        self.assertEqual(touched_segments(1, offset=8), 4)
        self.assertEqual(touched_segments(0), 1)  # broadcast, not a strided load

    def test_tile_phases_against_direct_product(self):
        rng = random.Random(9)
        for n in (0, 1, 3, 7, 15, 16, 17, 31, 33):
            a = [[rng.randrange(-3, 4) for _ in range(n)] for _ in range(n)]
            b = [[rng.randrange(-3, 4) for _ in range(n)] for _ in range(n)]
            before = ([r[:] for r in a], [r[:] for r in b])
            expected = [[sum(a[i][k] * b[k][j] for k in range(n))
                         for j in range(n)] for i in range(n)]
            for tile in (1, 2, 4, 16):
                with self.subTest(n=n, tile=tile):
                    self.assertEqual(model_tiled_matmul(a, b, tile), expected)
                    self.assertEqual((a, b), before)

    def test_invalid_inputs(self):
        for n, threads in ((-1, 32), (2, 0)):
            with self.assertRaises(ValueError):
                launch_indices(n, threads)
        for a, b, tile in (([[1]], [], 1), ([[1, 2]], [[1]], 1), ([], [], 0)):
            with self.assertRaises(ValueError):
                model_tiled_matmul(a, b, tile)


if __name__ == '__main__':
    unittest.main()
