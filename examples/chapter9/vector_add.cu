// Build from the project root with nvcc; see README.md for platform details.
#include "cuda_check.cuh"
#include <cmath>
#include <vector>

__global__ void add(const float *a, const float *b, float *c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

static void run_case(int n) {
    if (n == 0) {                         // never launch a zero-sized grid
        std::printf("vector n=0 skipped (empty result)\n");
        return;
    }
    std::vector<float> a(n), b(n), c(n);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i % 13 - 6) * 0.25f;
        b[i] = static_cast<float>(i % 7 - 3) * 0.5f;
    }
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_a), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_b), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_c), bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));

    constexpr int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());        // immediate launch errors
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop)); // wait; report execution errors
    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));

    for (int i = 0; i < n; ++i) {
        const float expected = a[i] + b[i];
        if (!std::isfinite(c[i]) ||
            std::fabs(c[i] - expected) > 1e-6f + 1e-5f * std::fabs(expected)) {
            std::fprintf(stderr, "vector mismatch at %d\n", i);
            std::exit(EXIT_FAILURE);
        }
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    std::printf("vector n=%d blocks=%d verified; kernel_ms=%g\n",
                n, blocks, static_cast<double>(kernel_ms));
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "A CUDA-capable NVIDIA GPU is required.\n");
        return EXIT_FAILURE;
    }
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));
    CUDA_CHECK(cudaSetDevice(0));
    std::printf("GPU=%s warp=%d maxThreadsPerBlock=%d\n", properties.name,
                properties.warpSize, properties.maxThreadsPerBlock);
    if (properties.maxThreadsPerBlock < 256) return EXIT_FAILURE;
    for (int n : {0, 1, 255, 256, 257, 1000}) run_case(n);
    std::puts("vector cases verified=6");
}
