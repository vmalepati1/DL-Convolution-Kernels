#include <cuda_runtime.h>
#include <iostream>

#define TILE_WIDTH 16
#define K 3
#define OUT_PER_THREAD 2 

__global__ void conv2d_kernel_3x3_regs_tile(const float* __restrict__ input,
                                            float* __restrict__ output,
                                            int H, int W) {
    // Shared memory tile with halo + padding to avoid bank conflicts
    __shared__ float tile[TILE_WIDTH + K - 1][TILE_WIDTH + K - 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row_o = blockIdx.y * TILE_WIDTH + ty * OUT_PER_THREAD;
    int col_o = blockIdx.x * TILE_WIDTH + tx * OUT_PER_THREAD;
    int row_i = row_o - 1;
    int col_i = col_o - 1;

    // Load shared memory tile (each thread loads multiple elements)
    for (int i = 0; i < OUT_PER_THREAD; ++i) {
        for (int j = 0; j < OUT_PER_THREAD; ++j) {
            int r = ty * OUT_PER_THREAD + i;
            int c = tx * OUT_PER_THREAD + j;
            int in_r = blockIdx.y * TILE_WIDTH + r - 1;
            int in_c = blockIdx.x * TILE_WIDTH + c - 1;
            if (in_r >= 0 && in_r < H && in_c >= 0 && in_c < W)
                tile[r][c] = input[in_r * W + in_c];
            else
                tile[r][c] = 0.0f;
        }
    }

    __syncthreads();

    // Store 3x3 kernel in registers
    float k00=1,k01=1,k02=1, k10=1,k11=1,k12=1, k20=1,k21=1,k22=1;

    // Compute 2x2 output patch per thread
    for (int i = 0; i < OUT_PER_THREAD; ++i) {
        for (int j = 0; j < OUT_PER_THREAD; ++j) {
            int out_r = ty * OUT_PER_THREAD + i;
            int out_c = tx * OUT_PER_THREAD + j;
            int global_r = blockIdx.y * TILE_WIDTH + out_r;
            int global_c = blockIdx.x * TILE_WIDTH + out_c;
            if (global_r < H && global_c < W) {
                float sum = 0.0f;
                sum += k00 * tile[out_r + 0][out_c + 0];
                sum += k01 * tile[out_r + 0][out_c + 1];
                sum += k02 * tile[out_r + 0][out_c + 2];
                sum += k10 * tile[out_r + 1][out_c + 0];
                sum += k11 * tile[out_r + 1][out_c + 1];
                sum += k12 * tile[out_r + 1][out_c + 2];
                sum += k20 * tile[out_r + 2][out_c + 0];
                sum += k21 * tile[out_r + 2][out_c + 1];
                sum += k22 * tile[out_r + 2][out_c + 2];
                output[global_r * W + global_c] = sum;
            }
        }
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

    dim3 block(TILE_WIDTH/OUT_PER_THREAD, TILE_WIDTH/OUT_PER_THREAD);
    dim3 grid((W + TILE_WIDTH - 1)/TILE_WIDTH, (H + TILE_WIDTH - 1)/TILE_WIDTH);

    // Measure kernel time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    conv2d_kernel_3x3_regs_tile<<<grid, block>>>(d_input, d_output, H, W);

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