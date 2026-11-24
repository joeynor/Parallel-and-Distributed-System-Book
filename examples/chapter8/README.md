# Chapter 8 — Designing Parallel Algorithms

Run from the project root using Python 3; only the standard library is required:

```sh
python3 examples/chapter8/parallel_patterns.py
python3 -m unittest discover -s examples/chapter8 -p 'test_*.py' -v
```

`parallel_patterns.py` contains an inclusive Hillis–Steele scan, an exclusive
Blelloch tree scan with zero padding, stable compaction, and square tiled matrix
multiplication with smaller edge tiles. These are **serial reference programs**
that expose the rounds and output ownership of parallel designs. They do not
create threads or processes and are not parallel benchmarks.

Expected demo output:

```text
scan=[3, 4, 8, 9, 14, 23, 25, 31]
3x3 tiled matrix product matches reference (tile=2)
exclusive=[0, 3, 4, 8]
compact=[7, 9, 6]
```

The tests compare both scans and compaction with independent sequential
specifications over exhaustive small inputs; check lengths around powers of
two; verify tiled products across matrix and tile sizes; verify inputs remain
unchanged; and reject invalid matrix shapes and tile sizes. Use numeric inputs
for the addition scans and list-of-list square matrices for multiplication.
Python integers avoid fixed-width integer overflow. Floating-point reassociation
can change rounding, so exact equality is not a general numerical error rule.

The chapter contains the algorithmic work/span assumptions, step-by-step scan
traces, compaction proof, wavefront and pipeline exercises, and worked answers.
API implementation details belong to Chapters 3–7 and 9; runtime measurement
belongs to Chapter 10.
