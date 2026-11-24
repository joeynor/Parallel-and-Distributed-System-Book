"""Executable reference algorithms for the scan and tiled-matrix lessons.

Run from the project root: python3 examples/chapter8/parallel_patterns.py
The staged scan models parallel rounds; Python itself executes them serially.
"""


def inclusive_scan(values):
    """Hillis-Steele scan: O(n log n) work, O(log n) parallel rounds."""
    stage = list(values)
    offset = 1
    while offset < len(stage):
        previous = stage
        stage = [previous[i] + (previous[i - offset] if i >= offset else 0)
                 for i in range(len(stage))]
        offset *= 2
    return stage


def tiled_matmul(a, b, tile):
    """Assign each output tile one owner; compute it using input tiles."""
    n = len(a)
    if not isinstance(tile, int) or isinstance(tile, bool):
        raise ValueError("tile size must be a positive integer")
    if tile <= 0 or any(len(row) != n for row in a + b) or len(b) != n:
        raise ValueError("square matrices and a positive tile size required")
    c = [[0 for _ in range(n)] for _ in range(n)]
    for ii in range(0, n, tile):
        for jj in range(0, n, tile):
            # Different (ii, jj) tiles have disjoint C elements.
            for kk in range(0, n, tile):
                for i in range(ii, min(ii + tile, n)):
                    for k in range(kk, min(kk + tile, n)):
                        for j in range(jj, min(jj + tile, n)):
                            c[i][j] += a[i][k] * b[k][j]
    return c


def exclusive_scan(values):
    """Blelloch addition scan; serial simulation of parallel tree levels."""
    n = len(values)
    if n == 0:
        return []
    size = 1 << (n - 1).bit_length()
    tree = list(values) + [0] * (size - n)
    width = 2
    while width <= size:                   # upsweep
        for right in range(width - 1, size, width):
            tree[right] += tree[right - width // 2]
        width *= 2                        # complete level first
    tree[-1] = 0                          # prefix before all inputs
    width = size
    while width >= 2:                     # downsweep
        for right in range(width - 1, size, width):
            left = right - width // 2
            left_sum = tree[left]         # save before overwriting
            tree[left] = tree[right]
            tree[right] += left_sum
        width //= 2                       # complete level first
    return tree[:n]


def stable_compact(values, keep):
    """Preserve input order using flags, exclusive scan, and scatter."""
    values = list(values)
    flags = [int(bool(keep(value))) for value in values]
    positions = exclusive_scan(flags)
    count = positions[-1] + flags[-1] if flags else 0
    output = [None] * count
    for i, value in enumerate(values):
        if flags[i]:
            output[positions[i]] = value   # unique retained destination
    return output


if __name__ == "__main__":
    assert inclusive_scan([3, 1, 4, 1, 5, 9, 2, 6]) == [3, 4, 8, 9, 14, 23, 25, 31]
    a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    b = [[9, 8, 7], [6, 5, 4], [3, 2, 1]]
    expected = [[sum(a[i][k] * b[k][j] for k in range(3))
                 for j in range(3)] for i in range(3)]
    assert tiled_matmul(a, b, 2) == expected  # edge tiles are smaller
    print("scan=[3, 4, 8, 9, 14, 23, 25, 31]")
    print("3x3 tiled matrix product matches reference (tile=2)")
    print("exclusive=" + str(exclusive_scan([3, 1, 4, 1])))
    print("compact=" + str(stable_compact([7, 2, 9, 4, 6], lambda x: x >= 5)))
