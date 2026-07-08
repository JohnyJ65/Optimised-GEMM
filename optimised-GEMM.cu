#define BLOCK_SIZE 16
#include <iostream>
#include <cuda_runtime.h>
#include <cstdint>

// Native CUDA Kernal, no optimization applied
__global__ void matrixMutiplyNative(const float *A, const float *B, float *C, int M, int N, int K)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // bounds checking, ensures threads don't operate on memory they should not manipulate

    if (row >= M || col >= N)
        return;

    float sum = 0.0;

    for (int k = 0; k < K; ++k)
    {
        float a = A[row * K + k];
        float b = B[k * N + col];
        sum += a * b;
    }
    C[row * N + col] = sum;
}

__global__ void MatrixMutiplyOptimised(const float *__restrict__ A, const float *__restrict__ B, float *__restrict__ C, int M, int N, int K)
{
    // As holds a 32x16 tile (transposed layout: [16][32])
    __shared__ float As[2][BLOCK_SIZE][BLOCK_SIZE * 2];
    // Bs holds a 16x32 tile ([16][32])
    __shared__ float Bs[2][BLOCK_SIZE][BLOCK_SIZE * 2];

    int numThreads = blockDim.x * blockDim.y;
    int threadID = threadIdx.y * blockDim.x + threadIdx.x;

    // Each block processes a 32x32 output matrix area
    int row0 = blockIdx.y * (BLOCK_SIZE * 2) + threadIdx.y * 2;
    int row1 = row0 + 1;

    int col0 = blockIdx.x * (BLOCK_SIZE * 2) + threadIdx.x * 2;
    int col1 = col0 + 1;

    float sum00 = 0.0f;
    float sum01 = 0.0f;
    float sum10 = 0.0f;
    float sum11 = 0.0f;

    int numTiles = (K + BLOCK_SIZE - 1) / BLOCK_SIZE;

    int total_float4 = (BLOCK_SIZE * (BLOCK_SIZE * 2)) / 4;

    // LOAD INITIAL TILES (Tile 0)
    for (int i = threadID; i < total_float4; i += numThreads)
    {
        int global_element_idx = i * 4;

        // Vectorized A Load (Tile 0)
        int rA = global_element_idx / (BLOCK_SIZE * 2);
        int cA = global_element_idx % (BLOCK_SIZE * 2);
        int aRow = blockIdx.y * (BLOCK_SIZE * 2) + rA;
        int aCol = cA;

        float4 valA = {0.0f, 0.0f, 0.0f, 0.0f};
        if (aRow < M)
        {
            size_t offsetA = (size_t)aRow * K + aCol;
            if ((((uintptr_t)&A[offsetA]) % 16 == 0) && (aCol + 3 < K))
            {
                valA = *reinterpret_cast<const float4 *>(&A[offsetA]);
            }
            else
            {
                if (aCol + 0 < K)
                    valA.x = A[offsetA + 0];
                if (aCol + 1 < K)
                    valA.y = A[offsetA + 1];
                if (aCol + 2 < K)
                    valA.z = A[offsetA + 2];
                if (aCol + 3 < K)
                    valA.w = A[offsetA + 3];
            }
        }
        As[0][cA + 0][rA] = valA.x;
        As[0][cA + 1][rA] = valA.y;
        As[0][cA + 2][rA] = valA.z;
        As[0][cA + 3][rA] = valA.w;

        // Vectorized B Load (Tile 0)
        int rB = global_element_idx / (BLOCK_SIZE * 2);
        int cB = global_element_idx % (BLOCK_SIZE * 2);
        int bRow = rB;
        int bCol = blockIdx.x * (BLOCK_SIZE * 2) + cB;

        float4 valB = {0.0f, 0.0f, 0.0f, 0.0f};
        if (bRow < K)
        {
            size_t offsetB = (size_t)bRow * N + bCol;
            if ((((uintptr_t)&B[offsetB]) % 16 == 0) && (bCol + 3 < N))
            {
                valB = *reinterpret_cast<const float4 *>(&B[offsetB]);
            }
            else
            {
                if (bCol + 0 < N)
                    valB.x = B[offsetB + 0];
                if (bCol + 1 < N)
                    valB.y = B[offsetB + 1];
                if (bCol + 2 < N)
                    valB.z = B[offsetB + 2];
                if (bCol + 3 < N)
                    valB.w = B[offsetB + 3];
            }
        }
        Bs[0][rB][cB + 0] = valB.x;
        Bs[0][rB][cB + 1] = valB.y;
        Bs[0][rB][cB + 2] = valB.z;
        Bs[0][rB][cB + 3] = valB.w;
    }

    __syncthreads();

    // MAIN PIPELINE LOOP
    for (int t = 0; t < numTiles; ++t)
    {
        int curr = t % 2;
        int next = 1 - curr;

        // 1. Prefetch NEXT tile (t + 1) into alternate buffer
        if (t + 1 < numTiles)
        {
            int nextAColBase = (t + 1) * BLOCK_SIZE;
            int nextBRowBase = (t + 1) * BLOCK_SIZE;

            for (int i = threadID; i < total_float4; i += numThreads)
            {
                int global_element_idx = i * 4;

                // Vectorized A Load
                int rA = global_element_idx / (BLOCK_SIZE * 2);
                int cA = global_element_idx % (BLOCK_SIZE * 2);
                int aRow = blockIdx.y * (BLOCK_SIZE * 2) + rA;
                int aCol = nextAColBase + cA;

                float4 valA = {0.0f, 0.0f, 0.0f, 0.0f};
                if (aRow < M)
                {
                    size_t offsetA = (size_t)aRow * K + aCol;
                    if ((((uintptr_t)&A[offsetA]) % 16 == 0) && (aCol + 3 < K))
                    {
                        valA = *reinterpret_cast<const float4 *>(&A[offsetA]);
                    }
                    else
                    {
                        if (aCol + 0 < K)
                            valA.x = A[offsetA + 0];
                        if (aCol + 1 < K)
                            valA.y = A[offsetA + 1];
                        if (aCol + 2 < K)
                            valA.z = A[offsetA + 2];
                        if (aCol + 3 < K)
                            valA.w = A[offsetA + 3];
                    }
                }
                As[next][cA + 0][rA] = valA.x;
                As[next][cA + 1][rA] = valA.y;
                As[next][cA + 2][rA] = valA.z;
                As[next][cA + 3][rA] = valA.w;

                // Vectorized B Load
                int rB = global_element_idx / (BLOCK_SIZE * 2);
                int cB = global_element_idx % (BLOCK_SIZE * 2);
                int bRow = nextBRowBase + rB;
                int bCol = blockIdx.x * (BLOCK_SIZE * 2) + cB;

                float4 valB = {0.0f, 0.0f, 0.0f, 0.0f};
                if (bRow < K)
                {
                    size_t offsetB = (size_t)bRow * N + bCol;
                    if ((((uintptr_t)&B[offsetB]) % 16 == 0) && (bCol + 3 < N))
                    {
                        valB = *reinterpret_cast<const float4 *>(&B[offsetB]);
                    }
                    else
                    {
                        if (bCol + 0 < N)
                            valB.x = B[offsetB + 0];
                        if (bCol + 1 < N)
                            valB.y = B[offsetB + 1];
                        if (bCol + 2 < N)
                            valB.z = B[offsetB + 2];
                        if (bCol + 3 < N)
                            valB.w = B[offsetB + 3];
                    }
                }
                Bs[next][rB][cB + 0] = valB.x;
                Bs[next][rB][cB + 1] = valB.y;
                Bs[next][rB][cB + 2] = valB.z;
                Bs[next][rB][cB + 3] = valB.w;
            }
        }

// 2. Compute using CURRENT buffer
#pragma unroll
        for (int k = 0; k < BLOCK_SIZE; ++k)
        {
            float a0 = As[curr][k][threadIdx.y * 2];
            float a1 = As[curr][k][threadIdx.y * 2 + 1];

            float b0 = Bs[curr][k][threadIdx.x * 2];
            float b1 = Bs[curr][k][threadIdx.x * 2 + 1];

            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum10 += a1 * b0;
            sum11 += a1 * b1;
        }

        // 3. Sync before advancing to the next tile step
        __syncthreads();
    }

    // Write results back to C (Safely within bounds)
    if (row0 < M && col0 < N)
        C[row0 * N + col0] = sum00;
    if (row0 < M && col1 < N)
        C[row0 * N + col1] = sum01;
    if (row1 < M && col0 < N)
        C[row1 * N + col0] = sum10;
    if (row1 < M && col1 < N)
        C[row1 * N + col1] = sum11;
}
int main()
{
    // Test cases

    // use 2048 as matrix demensions, far larger than caches on modern GPUs
    const int M = 2048;
    const int N = 2048;
    const int K = 2048;

    size_t sizeA = (size_t)M * K * sizeof(float);
    size_t sizeB = (size_t)K * N * sizeof(float);
    size_t sizeC = (size_t)M * N * sizeof(float);

    float *h_A = (float *)malloc(sizeA);
    float *h_B = (float *)malloc(sizeB);
    float *h_C_native = (float *)malloc(sizeC);
    float *h_C_opt = (float *)malloc(sizeC);

    for (int i = 0; i < M * K; ++i)
        h_A[i] = 1.0f;
    for (int i = 0; i < K * N; ++i)
        h_B[i] = 2.0f;

    float *d_A, *d_B, *d_C_native, *d_C_opt;

    cudaMalloc(&d_A, sizeA);
    cudaMalloc(&d_B, sizeB);
    cudaMalloc(&d_C_native, sizeC);
    cudaMalloc(&d_C_opt, sizeC);

    cudaMemcpy(d_A, h_A, sizeA, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, sizeB, cudaMemcpyHostToDevice);
    cudaMemset(d_C_native, 0, sizeC);
    cudaMemset(d_C_opt, 0, sizeC);

    dim3 blockNative(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridNative((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);

    dim3 blockOpt(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridOpt((N + (BLOCK_SIZE * 2) - 1) / (BLOCK_SIZE * 2), (M + (BLOCK_SIZE * 2) - 1) / (BLOCK_SIZE * 2));

    std::cout << "Starting Profiling Test Cases..." << '\n';

    matrixMutiplyNative<<<gridNative, blockNative>>>(d_A, d_B, d_C_native, M, N, K);
    cudaDeviceSynchronize();

    matrixMutiplyNative<<<gridNative, blockNative>>>(d_A, d_B, d_C_native, M, N, K);
    cudaDeviceSynchronize();

    MatrixMutiplyOptimised<<<gridOpt, blockOpt>>>(d_A, d_B, d_C_opt, M, N, K);
    cudaDeviceSynchronize();

    MatrixMutiplyOptimised<<<gridOpt, blockOpt>>>(d_A, d_B, d_C_opt, M, N, K);
    cudaDeviceSynchronize();

    std::cout << "Profiling Test Cases completed successfully." << '\n';

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C_native);
    cudaFree(d_C_opt);
    free(h_A);
    free(h_B);
    free(h_C_native);
    free(h_C_opt);

    return 0;
}