#include <cuda_runtime.h>
#include <iostream>

#define CHECK_CUDA(err) \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl; \
        exit(EXIT_FAILURE); \
    }

__global__ void conv2dKernel(const float* input, const float* kernel, float* output,
                              int H, int W, int K) {
    // Column index
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    // Row index
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    int pad = K / 2;

    if (x >= W || y >= H) return;

    float sum = 0.0f;

    for (int ky = 0; ky < K; ++ky) {
        for (int kx = 0; kx < K; ++kx) {
            int ix = x + kx - pad;
            int iy = y + ky - pad;

            if (ix >= 0 && ix < W && iy >= 0 && iy < H) {
                sum += input[iy * W + ix] * kernel[ky * K + kx];
            }
        }
    }

    output[y * W + x] = sum;
}

int main() {
    const int H = 8;       // input height
    const int W = 8;       // input width
    const int K = 3;       // kernel size

    float hInputImage[H*W];
    float hKernel[K*K];
    float hOutput[H*W];

    for(int i = 0; i < H * W; i++) hInputImage[i] = 1.0f; 
    for(int i = 0; i < K * K; i++) hKernel[i] = 1.0f;

    float *dInput, *dKernel, *dOutput;

    CHECK_CUDA(cudaMalloc(&dInput, H * W * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dKernel, K * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dOutput, H * W * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(dInput, hInputImage, H  * W * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dKernel, hKernel, K * K * sizeof(float), cudaMemcpyHostToDevice));

    dim3 blockSize(16, 16);
    dim3 numBlocks((W + blockSize.x - 1)/blockSize.x, (H + blockSize.y - 1)/blockSize.y);

    conv2dKernel<<<numBlocks, blockSize>>>(dInput, dKernel, dOutput, H, W, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(hOutput, dOutput, H*W*sizeof(float), cudaMemcpyDeviceToHost));

    std::cout << "Output:\n";
    for(int i = 0; i < H; i++){
        for(int j = 0; j < W; j++){
            std::cout << hOutput[i*W + j] << " ";
        }
        std::cout << "\n";
    }

    cudaFree(dInput);
    cudaFree(dKernel);
    cudaFree(dOutput);

    return 0;
}