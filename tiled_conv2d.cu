#include <cuda_runtime.h>
#include <iostream>

#define TILE_WIDTH 16  // size of thread block tile

__global__ void conv2d_kernel(const float* __restrict__ input,
                              const float* __restrict__ kernel,
                              float* __restrict__ output,
                              int H, int W, int K) {
    // Shared memory tile with halo for convolution
    __shared__ float tile[TILE_WIDTH + 16][TILE_WIDTH + 16]; // max K=16

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row_o = blockIdx.y * TILE_WIDTH + ty;
    int col_o = blockIdx.x * TILE_WIDTH + tx;

    int row_i = row_o - K / 2;
    int col_i = col_o - K / 2;

    // Load input tile into shared memory
    if (row_i >= 0 && row_i < H && col_i >= 0 && col_i < W)
        tile[ty][tx] = input[row_i * W + col_i];
    else
        tile[ty][tx] = 0.0f; // zero padding
    __syncthreads();

    // Only compute for threads inside the output bounds
    if (row_o < H && col_o < W) {
        float sum = 0.0f;
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < K; j++) {
                sum += kernel[i * K + j] * tile[ty + i][tx + j];
            }
        }
        output[row_o * W + col_o] = sum;
    }
}

int main() {
    int H = 256, W = 256;
    int K = 3;

    float *h_input = new float[H*W];
    float *h_kernel = new float[K*K];
    float *h_output = new float[H*W];

    // Initialize input and kernel
    for(int i=0;i<H*W;i++) h_input[i] = 1.0f;
    for(int i=0;i<K*K;i++) h_kernel[i] = 1.0f;

    float *d_input, *d_kernel, *d_output;
    cudaMalloc(&d_input, H*W*sizeof(float));
    cudaMalloc(&d_kernel, K*K*sizeof(float));
    cudaMalloc(&d_output, H*W*sizeof(float));

    cudaMemcpy(d_input, h_input, H*W*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, K*K*sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid((W + TILE_WIDTH - 1)/TILE_WIDTH, (H + TILE_WIDTH - 1)/TILE_WIDTH);

    cudaEvent_t start;
    cudaEvent_t stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    conv2d_kernel<<<grid, block>>>(d_input, d_kernel, d_output, H, W, K);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);    

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Kernel execution time: " << milliseconds << " ms\n";

    cudaMemcpy(h_output, d_output, H*W*sizeof(float), cudaMemcpyDeviceToHost);

    std::cout << "Output[0,0] = " << h_output[0] << std::endl;

    cudaFree(d_input);
    cudaFree(d_kernel);
    cudaFree(d_output);
    delete[] h_input;
    delete[] h_kernel;
    delete[] h_output;

    return 0;
}