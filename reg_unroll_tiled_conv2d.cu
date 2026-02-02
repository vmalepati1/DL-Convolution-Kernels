#include <cuda_runtime.h>
#include <iostream>

#define TILE_WIDTH 16
#define K 3

__global__ void conv2d_kernel_3x3_regs(const float* __restrict__ input,
                                       float* __restrict__ output,
                                       int H, int W) {
    // Shared memory tile + halo
    __shared__ float tile[TILE_WIDTH + 2][TILE_WIDTH + 2];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row_o = blockIdx.y * TILE_WIDTH + ty;
    int col_o = blockIdx.x * TILE_WIDTH + tx;
    int row_i = row_o - 1;
    int col_i = col_o - 1;

    // Load input into shared memory with zero-padding
    if (row_i >= 0 && row_i < H && col_i >= 0 && col_i < W)
        tile[ty][tx] = input[row_i * W + col_i];
    else
        tile[ty][tx] = 0.0f;

    __syncthreads();

    if (row_o < H && col_o < W) {
        // Store 3x3 kernel values in registers
        float k00 = 1.0f, k01 = 1.0f, k02 = 1.0f;
        float k10 = 1.0f, k11 = 1.0f, k12 = 1.0f;
        float k20 = 1.0f, k21 = 1.0f, k22 = 1.0f;

        // Unrolled convolution
        float sum = 0.0f;
        sum += k00 * tile[ty + 0][tx + 0];
        sum += k01 * tile[ty + 0][tx + 1];
        sum += k02 * tile[ty + 0][tx + 2];
        sum += k10 * tile[ty + 1][tx + 0];
        sum += k11 * tile[ty + 1][tx + 1];
        sum += k12 * tile[ty + 1][tx + 2];
        sum += k20 * tile[ty + 2][tx + 0];
        sum += k21 * tile[ty + 2][tx + 1];
        sum += k22 * tile[ty + 2][tx + 2];

        output[row_o * W + col_o] = sum;
    }
}

int main() {
    int H = 256, W = 256;

    float *h_input = new float[H*W];
    float *h_output = new float[H*W];

    for (int i = 0; i < H*W; i++) h_input[i] = 1.0f;

    float *d_input, *d_output;
    cudaMalloc(&d_input, H*W*sizeof(float));
    cudaMalloc(&d_output, H*W*sizeof(float));
    cudaMemcpy(d_input, h_input, H*W*sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid((W + TILE_WIDTH - 1) / TILE_WIDTH, (H + TILE_WIDTH - 1) / TILE_WIDTH);

    // Measure kernel time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    conv2d_kernel_3x3_regs<<<grid, block>>>(d_input, d_output, H, W);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Kernel execution time: " << milliseconds << " ms\n";

    cudaMemcpy(h_output, d_output, H*W*sizeof(float), cudaMemcpyDeviceToHost);
    std::cout << "Output[0,0] = " << h_output[0] << std::endl;

    cudaFree(d_input);
    cudaFree(d_output);
    delete[] h_input;
    delete[] h_output;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}