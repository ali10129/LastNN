#include <cuda_runtime.h>
#define TILE_DIM 16

extern "C" __inline__ __device__ float semiMul(float a, float b)
{
    unsigned int d1 = *(unsigned int *)&a;
    unsigned int d2 = *(unsigned int *)&b;

    unsigned int d3 = 0;

    unsigned short ed1 = ((d1 >> 23) & 0xFFu);
    unsigned short ed2 = ((d2 >> 23) & 0xFFu);

    bool underflow = (ed1 == 0) | (ed2 == 0) | ((ed1 + ed2) <= 127u);
    bool overflow = ((ed1 + ed2) >= (255u + 127u));

    if (underflow)
        d3 = 0;
    else if (overflow)
    {
        d3 = ((d1 ^ d2) | (255u << 23)) & ((256u + 255u) << 23);
    }
    else
        d3 = (d1 + d2) - (127 << 23);

    return *(float *)&d3;
}
//////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiHadamardScalar(float Scaler, float *A, float *Out, int H, int W)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;
    int idx = (row * W) + col;

    if ((row < H) && (col < W))
    {
        Out[idx] = semiMul(Scaler, A[idx]);
    }
}
////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiHadamard(float *A, float *B, float *C, int H, int W)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;
    int idx = (row * W) + col;

    if ((row < H) && (col < W))
    {
        C[idx] = semiMul(A[idx], B[idx]);
    }
}
///////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiMAC(float *A, float *B, float *C, int m, int k, int n)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;

    int thrX = threadIdx.x;
    int thrY = threadIdx.y;

    // to accumulate partial values of each element in C
    float elementCa = 0.0f;
    for (int t = 0; t < (((k - 1) / TILE_DIM) + 1); t++)
    {
        // Create 2 tiles for matrix A and B at the shared memory
        __shared__ float ATile[TILE_DIM][TILE_DIM];
        __shared__ float BTile[TILE_DIM][TILE_DIM];

        // threads to load matrix A to shared memory
        if ((row < m) && (((t * TILE_DIM) + thrX) < k))
            ATile[thrY][thrX] = A[(row * k) + (t * TILE_DIM) + thrX];
        else
            ATile[thrY][thrX] = 0.0f;

        // threads to load matrix B to shared memory
        if ((((t * TILE_DIM) + thrY) < k) && (col < n))
            BTile[thrY][thrX] = B[(((t * TILE_DIM) + thrY) * n) + col];
        else
            BTile[thrY][thrX] = 0.0f;

        __syncthreads();

        register float elementC = 0.0f;
#pragma unroll
        for (int i = 0; i < TILE_DIM; i++)
        {
            elementC += semiMul(ATile[thrY][i], BTile[i][thrX]);
        }
        elementCa += elementC;
        __syncthreads();
    }

    // copy final element value to the C matrix
    if ((row < m) && (col < n))
    {
        C[(row * n) + col] = elementCa;
    }
}