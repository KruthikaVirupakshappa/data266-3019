/*
 * Matrix multiplication: CPU baseline vs. CUDA GPU kernel.
 * C = A * B, all matrices are N x N, row-major, single precision.
 *
 * Usage: ./matmul N
 */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,    \
                    cudaGetErrorString(err));                                \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

// Threads per block, in each dimension. 16x16 = 256 threads/block, a
// standard choice that is a multiple of the 32-thread warp size and fits
// comfortably within the max 1024 threads/block limit on all CUDA GPUs.
#define BLOCK_DIM 16

// ---------------------------------------------------------------------------
// GPU kernel
// ---------------------------------------------------------------------------
// Parallelization strategy:
//   - The output matrix C (N x N) is tiled into a 2D grid of thread BLOCKS.
//     Each block is BLOCK_DIM x BLOCK_DIM = 16x16 THREADS.
//   - Every individual THREAD is responsible for computing exactly one
//     output element C[row][col]. There is no work-sharing within a thread
//     across multiple output elements (in this naive version).
//   - The grid is sized with ceil(N / BLOCK_DIM) blocks in each dimension so
//     that the whole N x N output is covered even when N is not a multiple
//     of BLOCK_DIM. Threads that land outside the matrix (row >= N or
//     col >= N) are masked off with a bounds check and simply do nothing.
//   - blockIdx.{x,y}  -> which tile of the output matrix this block owns.
//   - threadIdx.{x,y} -> which element within that tile this thread owns.
//   - Global row/col are recovered as:
//         row = blockIdx.y * blockDim.y + threadIdx.y
//         col = blockIdx.x * blockDim.x + threadIdx.x
//   - All threads across all blocks execute concurrently (subject to how
//     many the GPU's Streaming Multiprocessors can host at once), giving
//     up to N*N-way parallelism for the N*N independent dot products.
__global__ void matMulKernel(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; // output row this thread owns
    int col = blockIdx.x * blockDim.x + threadIdx.x; // output col this thread owns

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------------------------
// CPU baseline (single-threaded, ikj loop order for better cache locality)
// ---------------------------------------------------------------------------
void matMulCPU(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N * N; ++i) C[i] = 0.0f;
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < N; ++k) {
            float a = A[i * N + k];
            const float *bRow = &B[k * N];
            float *cRow = &C[i * N];
            for (int j = 0; j < N; ++j) {
                cRow[j] += a * bRow[j];
            }
        }
    }
}

void fillRandom(float *M, int N) {
    for (int i = 0; i < N * N; ++i) {
        M[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

int main(int argc, char **argv) {
    int N = 256;
    if (argc > 1) N = atoi(argv[1]);
    printf("Matrix size: %d x %d\n", N, N);

    size_t bytes = static_cast<size_t>(N) * N * sizeof(float);

    float *hA = (float *)malloc(bytes);
    float *hB = (float *)malloc(bytes);
    float *hC_cpu = (float *)malloc(bytes);
    float *hC_gpu = (float *)malloc(bytes);

    srand(42);
    fillRandom(hA, N);
    fillRandom(hB, N);

    // ---------------- CPU baseline ----------------
    clock_t cpuStart = clock();
    matMulCPU(hA, hB, hC_cpu, N);
    clock_t cpuEnd = clock();
    double cpuMs = 1000.0 * (double)(cpuEnd - cpuStart) / CLOCKS_PER_SEC;

    // ---------------- GPU path ----------------
    float *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, bytes));
    CHECK_CUDA(cudaMalloc(&dB, bytes));
    CHECK_CUDA(cudaMalloc(&dC, bytes));

    cudaEvent_t evH2DStart, evH2DEnd, evKernelStart, evKernelEnd, evD2HStart, evD2HEnd;
    CHECK_CUDA(cudaEventCreate(&evH2DStart));
    CHECK_CUDA(cudaEventCreate(&evH2DEnd));
    CHECK_CUDA(cudaEventCreate(&evKernelStart));
    CHECK_CUDA(cudaEventCreate(&evKernelEnd));
    CHECK_CUDA(cudaEventCreate(&evD2HStart));
    CHECK_CUDA(cudaEventCreate(&evD2HEnd));

    // Host -> Device transfer
    CHECK_CUDA(cudaEventRecord(evH2DStart));
    CHECK_CUDA(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaEventRecord(evH2DEnd));

    // Grid/block configuration
    dim3 block(BLOCK_DIM, BLOCK_DIM);                                   // 16x16 = 256 threads/block
    dim3 grid((N + BLOCK_DIM - 1) / BLOCK_DIM, (N + BLOCK_DIM - 1) / BLOCK_DIM);
    printf("Grid: (%d, %d) blocks, Block: (%d, %d) threads => %d threads/block, %d total threads (>= %d needed)\n",
           grid.x, grid.y, block.x, block.y, block.x * block.y,
           grid.x * grid.y * block.x * block.y, N * N);

    CHECK_CUDA(cudaEventRecord(evKernelStart));
    matMulKernel<<<grid, block>>>(dA, dB, dC, N);
    CHECK_CUDA(cudaEventRecord(evKernelEnd));
    CHECK_CUDA(cudaGetLastError());

    // Device -> Host transfer
    CHECK_CUDA(cudaEventRecord(evD2HStart));
    CHECK_CUDA(cudaMemcpy(hC_gpu, dC, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(evD2HEnd));

    CHECK_CUDA(cudaEventSynchronize(evD2HEnd));

    float h2dMs = 0, kernelMs = 0, d2hMs = 0;
    CHECK_CUDA(cudaEventElapsedTime(&h2dMs, evH2DStart, evH2DEnd));
    CHECK_CUDA(cudaEventElapsedTime(&kernelMs, evKernelStart, evKernelEnd));
    CHECK_CUDA(cudaEventElapsedTime(&d2hMs, evD2HStart, evD2HEnd));
    float transferMs = h2dMs + d2hMs;
    float gpuEndToEndMs = h2dMs + kernelMs + d2hMs;

    // ---------------- Correctness check ----------------
    double maxDiff = 0.0;
    for (int i = 0; i < N * N; ++i) {
        double diff = fabs((double)hC_cpu[i] - (double)hC_gpu[i]);
        if (diff > maxDiff) maxDiff = diff;
    }

    // ---------------- Report ----------------
    printf("CPU_MS=%.3f\n", cpuMs);
    printf("GPU_KERNEL_MS=%.3f\n", kernelMs);
    printf("H2D_MS=%.3f\n", h2dMs);
    printf("D2H_MS=%.3f\n", d2hMs);
    printf("TRANSFER_MS=%.3f\n", transferMs);
    printf("GPU_END_TO_END_MS=%.3f\n", gpuEndToEndMs);
    printf("SPEEDUP_END_TO_END=%.3f\n", cpuMs / gpuEndToEndMs);
    printf("MAX_ABS_DIFF=%g\n", maxDiff);

    free(hA); free(hB); free(hC_cpu); free(hC_gpu);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    cudaEventDestroy(evH2DStart); cudaEventDestroy(evH2DEnd);
    cudaEventDestroy(evKernelStart); cudaEventDestroy(evKernelEnd);
    cudaEventDestroy(evD2HStart); cudaEventDestroy(evD2HEnd);

    return 0;
}
