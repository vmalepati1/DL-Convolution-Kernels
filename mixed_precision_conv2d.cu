#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <cmath>

#define TILE 16

__global__ void matMulMixedPrecision(const __half *A, const __half *B, float *C, int M, int N, int K) {
    // Block row and column
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread row and column within block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Allocate shared memory for tiles
    __shared__ __half As[TILE][TILE];
    __shared__ __half Bs[TILE][TILE];

    // Row and col of C element computed by this thread
    int row = blockRow * TILE + threadRow;
    int col = blockCol * TILE + threadCol;

    // Accumulator in FP32
    float sum = 0.0f;

    // Loop over tiles of A and B
    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        // Load elements into shared memory
        if (row < M && t * TILE + threadCol < K)
            As[threadRow][threadCol] = A[row * K + t * TILE + threadCol];
        else
            As[threadRow][threadCol] = __float2half(0.0f);

        if (t * TILE + threadRow < K && col < N)
            Bs[threadRow][threadCol] = B[(t * TILE + threadRow) * N + col];
        else
            Bs[threadRow][threadCol] = __float2half(0.0f);

        __syncthreads();

        // Multiply the tile
        for (int k = 0; k < TILE; ++k) {
            sum += __half2float(As[threadRow][k]) * __half2float(Bs[k][threadCol]);
        }

        __syncthreads();
    }

    // Write result to C
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// Helper function to check for CUDA errors
#define CHECK_CUDA(err) \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; \
        exit(EXIT_FAILURE); \
    }

int main() {
    int M = 128; // Rows of A and C
    int K = 256; // Columns of A, Rows of B
    int N = 128; // Columns of B and C

    std::cout << "Matrix sizes: A(" << M << "x" << K << ") B(" << K << "x" << N << ") C(" << M << "x" << N << ")\n";

    // Host memory
    std::vector<__half> h_A(M*K);
    std::vector<__half> h_B(K*N);
    std::vector<float> h_C(M*N, 0.0f);

    // Initialize A and B with random values
    for (int i = 0; i < M*K; ++i)
        h_A[i] = __float2half(static_cast<float>(rand()) / RAND_MAX);

    for (int i = 0; i < K*N; ++i)
        h_B[i] = __float2half(static_cast<float>(rand()) / RAND_MAX);

    // Device memory
    __half *d_A, *d_B;
    float *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, M*K*sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_B, K*N*sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_C, M*N*sizeof(float)));

    // Copy data to device
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), M*K*sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), K*N*sizeof(__half), cudaMemcpyHostToDevice));

    // Launch kernel
    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    matMulMixedPrecision<<<blocks, threads>>>(d_A, d_B, d_C, M, N, K);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Copy result back
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, M*N*sizeof(float), cudaMemcpyDeviceToHost));

    // Optional: verify result for a few elements
    std::cout << "Sample C values:\n";
    for (int i = 0; i < std::min(M, 5); ++i) {
        for (int j = 0; j < std::min(N, 5); ++j)
            std::cout << h_C[i*N + j] << " ";
        std::cout << "\n";
    }

    // Free device memory
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}