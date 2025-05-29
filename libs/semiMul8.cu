#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define TILE_DIM 16

extern "C" __inline__ __device__ __half semiMul(__half a, __half b)
{
    unsigned short d1 = __half_as_ushort(a) & 0xff00u;
    unsigned short d2 = __half_as_ushort(b) & 0xff00u;

    unsigned short d3 = 0;

    unsigned char ed1 = ((d1) >> 10) & 0x1fu;
    unsigned char ed2 = ((d2) >> 10) & 0x1fu;

    bool underflow = (ed1 == 0) | (ed2 == 0) | ((ed1 + ed2) <= 15u);
    bool overflow = ((ed1 + ed2) >= (31u + 15u));

    if (underflow)
        d3 = 0;
    else if (overflow)
    {
        d3 = ((d1 ^ d2) | (31u << 10)) & ((32u + 31u) << 10);
    }
    else
        d3 = (d1 + d2) - (15 << 10);

    return __ushort_as_half(d3 & 0xff00);
}
//////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiHadamardScalar(__half Scaler, __half *A, __half *Out, int H, int W)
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
extern "C" __global__ void semiHadamard(__half *A, __half *B, __half *C, int H, int W)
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
extern "C" __global__ void semiMAC(__half *A, __half *B, __half *C, int m, int k, int n)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;

    int thrX = threadIdx.x;
    int thrY = threadIdx.y;

    // to accumulate partial values of each element in C
    __half elementCa = 0;
    for (int t = 0; t < (((k - 1) / TILE_DIM) + 1); t++)
    {
        // Create 2 tiles for matrix A and B at the shared memory
        __shared__ __half ATile[TILE_DIM][TILE_DIM];
        __shared__ __half BTile[TILE_DIM][TILE_DIM];

        // threads to load matrix A to shared memory
        if ((row < m) && (((t * TILE_DIM) + thrX) < k))
            ATile[thrY][thrX] = A[(row * k) + (t * TILE_DIM) + thrX];
        else
            ATile[thrY][thrX] = 0;

        // threads to load matrix B to shared memory
        if ((((t * TILE_DIM) + thrY) < k) && (col < n))
            BTile[thrY][thrX] = B[(((t * TILE_DIM) + thrY) * n) + col];
        else
            BTile[thrY][thrX] = 0;

        __syncthreads();

        // calculate a partial value of thread element in C
        static_assert(
            __CUDA_ARCH__ >= 530,
            "\n\n===>>>"
            "\t[Device error during Compile] __CUDA_ARCH__ < 530, "
            "so  __hadd is not properly defined for your gpu! "
            "Please use another gpu architecture\n\n");

        register __half elementC = 0;
#pragma unroll
        for (int i = 0; i < TILE_DIM; i++)
        {
            elementC = __hadd(elementC, semiMul(ATile[thrY][i], BTile[i][thrX]));
        }
        elementCa = __hadd(elementCa, elementC);
        __syncthreads();
    }

    // copy final element value to the C matrix
    if ((row < m) && (col < n))
    {
        C[(row * n) + col] = elementCa;
    }
}