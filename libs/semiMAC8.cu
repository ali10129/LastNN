#include <cuda_runtime.h>
#include <cuda_fp16.h>

// #define MASK_HALF(x) __ushort_as_half(__half_as_ushort(x) & 0xff00u)
// #define MASK_HALF0(x) __ushort_as_half(__half_as_ushort(x) & 0xffc0u)
// #define my__hadd00(a, b) MASK_HALF(__hadd(MASK_HALF(a), MASK_HALF(b)))
// #define my__hadd(a, b) __hadd(a, b)
// #define my__hadd(a, b) MASK_HALF0(__hadd(MASK_HALF0(a), MASK_HALF(b)))
#define my__hadd00(a, b) semiAdd00(a, b)
#define my__hadd(a, b) semiAdd(a, b)

__inline__ __device__ __half semiAdd00(__half a, __half b)
{
    const unsigned char d1 = (__half_as_ushort(a) >> 8) & 0xff;
    const unsigned char d2 = (__half_as_ushort(b) >> 8) & 0xff;

    const char ed1 = (d1 >> 2) & 0x1F;
    const char ed2 = (d2 >> 2) & 0x1F;

    const bool oppositeSigns = ((d1 ^ d2) & 0x80u) != 0;

    // Handle special cases
    if (ed1 == 0)
        return __ushort_as_half(d2 << 8);
    if (ed2 == 0)
        return __ushort_as_half(d1 << 8);
    if (ed1 == 0x1F || ed2 == 0x1F)
        assert(false);

    signed char diff = ed1 - ed2;
    unsigned char d3 = (diff >= 0) ? d1 : d2;
    diff = abs(diff);

    // Apply semi-add logic
    if (!oppositeSigns)
    {
        if (diff == 0)
            d3 += 4;
        else if (diff == 1)
            d3 += 2;
        else if (diff == 2)
            d3 += 1;
    }
    else
    {
        if (diff == 0)
            d3 &= 0x84u;
        else if (diff == 1)
            d3 -= 2;
        else if (diff == 2)
            d3 -= 1;
        else if (diff < 5 && ((ed1) > 18))
            d3 -= 1;
    }
    return __ushort_as_half(d3 << 8);
}
__inline__ __device__ __half semiAdd(__half a, __half b)
{
    const unsigned char d1 = (__half_as_ushort(a) >> 8) & 0xff;
    const unsigned char d2 = (__half_as_ushort(b) >> 8) & 0xff;

    const char ed1 = (d1 >> 2) & 0x1F;
    const char ed2 = (d2 >> 2) & 0x1F;

    const bool oppositeSigns = ((d1 ^ d2) & 0x80u) != 0;

    // Handle special cases
    if (ed1 == 0)
        return __ushort_as_half(d2 << 8);
    if (ed2 == 0)
        return __ushort_as_half(d1 << 8);
    if (ed1 == 0x1F || ed2 == 0x1F)
        assert(false);

    signed char diff = ed1 - ed2;
    unsigned char d3 = (diff >= 0) ? d1 : d2;
    diff = abs(diff);

    // Apply semi-add logic
    if (!oppositeSigns)
    {
        if (diff == 0)
            d3 += 4;
        else if (diff == 1)
            d3 += 2;
        else if (diff == 2)
            d3 += 1;
    }
    else
    {
        if (diff == 0)
            d3 &= 0x84u;
        else if (diff == 1)
            d3 -= 2;
        else if (diff == 2)
            d3 -= 1;
        // else if (diff < 5 && ((ed1) > 18))
        //     d3 -= 1;
    }
    return __ushort_as_half(d3 << 8);
}
///////////////////////////////////////////////////////////////////////////////
__global__ void addMatrixWithBroadcast(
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
            M[(row * colsM) + col] = my__hadd00(a, b);
        }
        else if ((colsV == 1) && (rowsV == rowsM))
        {
            b = V_or_M[row]; // Column vector broadcasting
            M[(row * colsM) + col] = my__hadd00(a, b);
        }
        else if ((rowsV == rowsM) && (colsV == colsM))
        {
            b = V_or_M[(row * colsM) + col];
            M[(row * colsM) + col] = my__hadd(a, b);
        }
        else if ((rowsV == 1) && (colsV == 1))
        {
            b = V_or_M[0]; // Scalar broadcast
            M[(row * colsM) + col] = my__hadd00(a, b);
        }
        else
        {
            assert(false);
        }
        // M[(row * colsM) + col] = my__hadd(a, b);
    }
}
// oV[r,1] += M[r,0...c]
__global__ void reduceByRow(__half *oV, const __half *M, int rows, int cols)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
    {
        register __half sum = 0;
#pragma unroll
        for (int j = 0; j < cols; ++j)
        {
            sum = my__hadd00(sum, M[(row * cols) + j]);
        }
        oV[row] = my__hadd00(sum, oV[row]);
    }
}
// oV[1,c] += M[0...r,c]
__global__ void reduceByColumn(__half *oV, const __half *M, int rows, int cols)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < cols)
    {
        register __half sum = 0;
#pragma unroll
        for (int i = 0; i < rows; ++i)
        {
            sum = my__hadd00(sum, M[(i * cols) + col]);
        }
        oV[col] = my__hadd00(sum, oV[col]);
    }
}
///////////////////////////////////////////////////////////////////////////////
__inline__ __device__ __half semiMul(__half a, __half b)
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
        d3 = ((d1 ^ d2) | (0x7c00u)) & (0xfc00u); // +- inf
    }
    else
        d3 = (d1 + d2) + ((32u + 15u + 2u) << 10); // - (15<<10)

    return __ushort_as_half(d3 & 0xff00);
}
//////////////////////////////////////////////////////////////////////////////
__global__ void semiHadamardScalar(__half Scaler, __half *A, __half *Out, int H, int W)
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
__global__ void semiHadamard(__half *A, __half *B, __half *C, int H, int W)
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
__global__ void semiMAC(__half *A, __half *B, __half *C, int m, int k, int n)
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
            elementC = my__hadd00(elementC, semiMul(ATile[thrY][i], BTile[i][thrX]));
        }
        elementCa = my__hadd00(elementCa, elementC);
        __syncthreads();
    }

    // copy final element value to the C matrix
    if ((row < m) && (col < n))
    {
        C[(row * n) + col] = elementCa;
    }
}
#undef my__hadd
#undef TILE_DIM