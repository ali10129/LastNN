#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define TILE_DIM 16

extern "C" __global__ void addMatrixWithBroadcast(
    __half *M, const __half *V_or_M,
    int rowsM, int colsM,
    int rowsV, int colsV)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rowsM && col < colsM)
    {
        register __half a = M[(row * colsM) + col];
        register __half b = 0;

        if ((rowsV == 1) && (colsV == colsM))
        {
            b = V_or_M[col]; // Row vector broadcasting
        }
        else if ((colsV == 1) && (rowsV == rowsM))
        {
            b = V_or_M[row]; // Column vector broadcasting
        }
        else if ((rowsV == rowsM) && (colsV == colsM))
        {
            b = V_or_M[(row * colsM) + col];
        }
        else if ((rowsV == 1) && (colsV == 1))
        {
            b = V_or_M[0]; // Scalar broadcast
        }
        else
        {
            return; // Invalid shape
        }
        M[(row * colsM) + col] = __hadd(a, b);
    }
}

extern "C" __global__ void reduceByRow(__half *oV, const __half *M, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        __half sum = 0;
        for (int j = 0; j < cols; ++j)
        {
            sum = __hadd(sum, M[row * cols + j]);
        }
        oV[row] = sum;
    }
}

extern "C" __global__ void reduceByColumn(__half *oV, const __half *M, int rows, int cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols)
    {
        __half sum = 0;
        for (int i = 0; i < rows; ++i)
        {
            sum = __hadd(sum, M[i * cols + col]);
        }
        oV[col] = sum;
    }
}

extern "C" __inline__ __device__ __half semiAdd(__half a, __half b)
{
    unsigned char d1 = (__half_as_ushort(a) >> 8) & 0xff;
    unsigned char d2 = (__half_as_ushort(b) >> 8) & 0xff;

    unsigned short d3 = 0;

    char ed1 = ((d1) >> 2) & 0x1f;
    char ed2 = ((d2) >> 2) & 0x1f;

    bool sign = (((d1 ^ d2) & 0x80) == 0x80);

    if (ed1 == 0)
        return b;
    if (ed2 == 0)
        return a;

    if (ed1 == 0x1f)
        return 0;
    if (ed2 == 0x1f)
        return 0;

    signed char diff = ed1 - ed2;

    if (diff < 0)
    {
        d3 = d2;
        diff = -diff;
    }
    else
    {
        d3 = d1;
    }

    if (!sign)
    {
        switch (diff)
        {
        case 0:
            d3 += 4;
            break;
        case 1:
            d3 += 2;
            break;
        case 2:
            d3 += 1;
            break;
        default:
            break;
        }
    }
    else
    {
        switch (diff)
        {
        case 0:
            d3 = 0;
            break;
        case 1:
            d3 -= 2;
            break;
        case 2:
            d3 -= 1;
            break;
        default:
            break;
        }
    }
    return __ushort_as_half(d3 << 8);
}
///////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiAddmm(__half *A, __half *B, __half *C, int H, int W)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;
    int idx = (row * W) + col;
    if ((row < H) && (col < W))
    {
        // C[idx] = __ushort_as_half(__half_as_ushort(__hadd(A[idx], B[idx])) & 0xff00u);
        C[idx] = __hadd(A[idx], B[idx]);
    }
}
///////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiAddmv(__half *A, __half *B, __half *C, int H, int W)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;
    int idx = (row * W) + col;
    if ((row < H) && (col < W))
    {
        // C[idx] = __ushort_as_half(__half_as_ushort(__hadd(A[idx], B[col])) & 0xff00u);
        C[idx] = __hadd(A[idx], B[col]);
    }
}
///////////////////////////////////////////////////////////////////////////////
extern "C" __global__ void semiAddvm(__half *A, __half *B, __half *C, int H, int W)
{
    int row = (blockIdx.y * blockDim.y) + threadIdx.y;
    int col = (blockIdx.x * blockDim.x) + threadIdx.x;
    int idx = (row * W) + col;
    if ((row < H) && (col < W))
    {
        // C[row] = __ushort_as_half(__half_as_ushort(__hadd(A[row], B[idx])) & 0xff00u);
        C[row] = __hadd(A[row], B[idx]);
    }
}
///////////////////////////////////////////////////////////////////////////////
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