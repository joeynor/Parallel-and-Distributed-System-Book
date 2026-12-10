# Chapter 9 — GPU Computing and CUDA

## Google Colab for students without a CUDA machine

Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and upload [chapter9_cuda.ipynb](chapter9_cuda.ipynb). Select an available NVIDIA GPU under **Runtime → Change runtime type**, save, and connect. Run the cells in order to check the environment, write the three source files, and build and run both CUDA C++ programs. Record the two verification lines listed below. If the runtime resets, rerun the cells from the top. If GPU capacity is unavailable, retry later or use a course GPU workstation.

## CUDA builds and runs (GPU machine)

Run from the project root in a terminal configured for CUDA.

```sh
nvidia-smi
nvcc --version
nvcc -std=c++17 -O2 -lineinfo examples/chapter9/vector_add.cu -o vector_add
nvcc -std=c++17 -O2 -lineinfo examples/chapter9/tiled_matmul.cu -o tiled_matmul
./vector_add
./tiled_matmul
```

For Windows use `.exe` output names and run the executable names from the
developer terminal. `nvidia-smi` reports driver information; check `nvcc`
separately to identify the installed compiler. Match GPU architecture and host
compiler support to the toolkit's installation documentation.

- `vector_add.cu`: checks sizes 0, 1, 255, 256, 257, 1000; reports device
  properties and kernel event intervals; compares every result with the host.
  A successful run ends with `vector cases verified=6`.
- `tiled_matmul.cu`: uses 16×16 blocks and shared tiles; checks sizes 0, 1, 3,
  15, 16, 17, 31, 33; compares every output with a double-accumulated host
  reference. A successful run ends with `matrix cases verified=8`.
- `cuda_check.cuh`: checks runtime return values and fails with a diagnostic.
  Both programs check immediate launch errors and wait for execution to finish.
  Allocations and events are released on normal completion. Fixed small sizes
  keep indexing arithmetic within the chosen integer types.

Empty inputs bypass kernel launch. Nonempty matrix blocks execute both barriers
uniformly, zero-fill out-of-range tile entries, and guard only the final output
store. The second barrier prevents overwrite while other threads still read.
The vector event interval excludes host-to-device and device-to-host copies;
single-run tiny-kernel times are demonstrations, not performance conclusions.
The tolerance checks are chosen for these bounded teaching inputs and are not a
universal numerical accuracy policy.

## Device checks (GPU machine)

```sh
compute-sanitizer --tool memcheck ./vector_add
compute-sanitizer --tool memcheck ./tiled_matmul
compute-sanitizer --tool racecheck ./tiled_matmul
compute-sanitizer --tool synccheck ./tiled_matmul
```

See NVIDIA's [Compute Sanitizer manual](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/).
Keep output comparisons and sanitizer checks: neither substitutes for the other.
