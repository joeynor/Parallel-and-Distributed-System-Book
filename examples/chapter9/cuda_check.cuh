#ifndef CHAPTER9_CUDA_CHECK_CUH
#define CHAPTER9_CUDA_CHECK_CUH
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

inline void check_cuda(cudaError_t status, const char *expression, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at line %d: %s: %s\n",
                     line, expression, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(expr) check_cuda((expr), #expr, __LINE__)
#endif
