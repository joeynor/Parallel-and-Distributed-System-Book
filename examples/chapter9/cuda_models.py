"""Portable teaching models, not CUDA emulation or GPU benchmarks."""


def launch_indices(n, threads=256):
    """Return active indices and tail threads in a rounded-up 1-D launch."""
    if n < 0 or threads <= 0:
        raise ValueError("nonnegative n and positive threads required")
    blocks = (n + threads - 1) // threads
    active = [b * threads + t for b in range(blocks)
              for t in range(threads) if b * threads + t < n]
    return active, blocks * threads - n


def touched_segments(stride, offset=0, lanes=32):
    """32-byte segment count for aligned float words; no cache/timing model."""
    return len({(4 * (offset + lane * stride)) // 32 for lane in range(lanes)})


def model_tiled_matmul(a, b, tile=16):
    """Serial model of the kernel's load, barrier, compute, barrier phases."""
    n = len(a)
    if tile <= 0 or len(b) != n or any(len(r) != n for r in a + b):
        raise ValueError("square matrices and positive tile required")
    c = [[0 for _ in range(n)] for _ in range(n)]
    for by in range((n + tile - 1) // tile):
        for bx in range((n + tile - 1) // tile):
            accum = [[0 for _ in range(tile)] for _ in range(tile)]
            for base in range(0, n, tile):
                shared_a = [[0 for _ in range(tile)] for _ in range(tile)]
                shared_b = [[0 for _ in range(tile)] for _ in range(tile)]
                # All logical threads complete loads before any computation.
                for ty in range(tile):
                    for tx in range(tile):
                        row, col = by * tile + ty, bx * tile + tx
                        if row < n and base + tx < n:
                            shared_a[ty][tx] = a[row][base + tx]
                        if base + ty < n and col < n:
                            shared_b[ty][tx] = b[base + ty][col]
                for ty in range(tile):
                    for tx in range(tile):
                        for k in range(tile):
                            accum[ty][tx] += shared_a[ty][k] * shared_b[k][tx]
                # All reads finish before the next shared-tile load.
            for ty in range(tile):
                for tx in range(tile):
                    row, col = by * tile + ty, bx * tile + tx
                    if row < n and col < n:
                        c[row][col] = accum[ty][tx]
    return c


if __name__ == '__main__':
    active, tail = launch_indices(1000)
    assert active == list(range(1000)) and tail == 24
    print('n=1000 blocks=4 active=1000 tail=24')
    counts = [touched_segments(s) for s in (1, 2, 4, 8)]
    assert counts == [4, 8, 16, 32]
    print('32-byte segments for strides 1,2,4,8: ' + str(counts))
    a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    b = [[9, 8, 7], [6, 5, 4], [3, 2, 1]]
    expected = [[30, 24, 18], [84, 69, 54], [138, 114, 90]]
    assert model_tiled_matmul(a, b, 2) == expected
    print('phase model: 3x3 matrix with tile=2 verified')
