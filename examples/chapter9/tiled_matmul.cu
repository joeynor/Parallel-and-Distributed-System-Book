// Square row-major matrices; one CUDA thread computes one output element.
#include "cuda_check.cuh"
#include <cmath>
#include <vector>

constexpr int TILE = 16;

__global__ void matmul_tiled(const float *a, const float *b, float *c, int n) {
    __shared__ float as[TILE][TILE];
    __shared__ float bs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;
    for (int base = 0; base < n; base += TILE) {
        const int ak = base + tx, bk = base + ty;
        as[ty][tx] = (row < n && ak < n) ? a[row * n + ak] : 0.0f;
        bs[ty][tx] = (bk < n && col < n) ? b[bk * n + col] : 0.0f;
        __syncthreads();                   // loaded values ready for readers
        for (int k = 0; k < TILE; ++k)
            sum += as[ty][k] * bs[k][tx];
        __syncthreads();                   // readers done before next loads
    }
    if (row < n && col < n) c[row * n + col] = sum;
}

static void run_case(int n) {
    if (n == 0) {
        std::puts("matrix n=0 skipped (empty result)");
        return;
    }
    const size_t elements = static_cast<size_t>(n) * n;
    const size_t bytes = elements * sizeof(float);
    std::vector<float> a(elements), b(elements), c(elements);
    for (size_t i = 0; i < elements; ++i) {
        a[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.25f;
        b[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.5f;
    }
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_a), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_b), bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_c), bytes));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes, cudaMemcpyHostToDevice));
    const dim3 block(TILE, TILE);
    const dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    matmul_tiled<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(c.data(), d_c, bytes, cudaMemcpyDeviceToHost));
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            double expected = 0.0;
            for (int k = 0; k < n; ++k)
                expected += static_cast<double>(a[row * n + k]) * b[k * n + col];
            const double actual = c[row * n + col];
            if (!std::isfinite(actual) ||
                std::fabs(actual - expected) > 1e-5 + 1e-4 * std::fabs(expected)) {
                std::fprintf(stderr, "matrix mismatch at (%d,%d)\n", row, col);
                std::exit(EXIT_FAILURE);
            }
        }
    }
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    std::printf("matrix n=%d grid=%ux%u tile=%d verified\n",
                n, grid.x, grid.y, TILE);
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::fprintf(stderr, "A CUDA-capable NVIDIA GPU is required.\n");
        return EXIT_FAILURE;
    }
    CUDA_CHECK(cudaSetDevice(0));
    for (int n : {0, 1, 3, 15, 16, 17, 31, 33}) run_case(n);
    std::puts("matrix cases verified=8");
}
