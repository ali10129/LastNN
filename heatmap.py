# %%

import numpy as np
import cupy as cp

import libs.NN as NN


NN.method_type = "semiMAC8"
NN.data_type = cp.float16

NN.init()
rng = cp.random.default_rng(1)

A1 = (cp.arange(0, 124, dtype=cp.uint16) << 8).view(cp.float16)
A2 = A1.copy()[:0:-1] * -1.0
A = cp.concatenate((A2, A1))
B = A.copy()

n = A.shape[0]

result = A[:, None] + B[None, :]

result = (result.view(cp.uint16) & 0xFF00).view(cp.float16)
# print(A)
print(result.shape)
print(result)

# %%

import matplotlib.pyplot as plt
import matplotlib.colors as colors

plt.imshow(
    cp.asnumpy((result.view(cp.uint16) & 0x7F00) >> 8),
    cmap="viridis",
    origin="lower",
)
plt.colorbar(label="uint8 value whitout sign")
plt.title("Heatmap")
plt.show()

plt.imshow(
    cp.asnumpy(result.astype(cp.float32)),
    cmap="viridis",
    origin="lower",
)
plt.colorbar(label="Value")
plt.title("Heatmap")
plt.show()


# Coordinates
x = np.arange(n)
y = np.arange(n)
X, Y = np.meshgrid(x, y)
Z = cp.asnumpy(result)  # from earlier

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, Z, cmap="viridis")

ax.set_xlabel("X index")
ax.set_ylabel("Y index")
ax.set_zlabel("Value")
plt.title(f"{n}x{n} 3D Surface")
plt.show()

# %%

cuda_source = r"""
#include <cuda_fp16.h>

extern "C" __device__
__half semiAdd(__half a, __half b)
{
    const unsigned char d1 = (__half_as_ushort(a) >> 8) & 0xff;
    const unsigned char d2 = (__half_as_ushort(b) >> 8) & 0xff;

    const char ed1 = (d1 >> 2) & 0x1F;
    const char ed2 = (d2 >> 2) & 0x1F;

    const bool oppositeSigns = ((d1 ^ d2) & 0x80u) != 0;

    if (ed1 == 0)
        return __ushort_as_half(d2 << 8);
    if (ed2 == 0)
        return __ushort_as_half(d1 << 8);
    if (ed1 == 0x1F || ed2 == 0x1F)
        assert(false);

    signed char diff = ed1 - ed2;
    unsigned char d3 = (diff >= 0) ? d1 : d2;
    diff = abs(diff);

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
    }
    return __ushort_as_half(d3 << 8);
}

extern "C" __global__
void semiAdd2DKernel(const __half* a, const __half* b, __half* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < n && j < n)
    {
        out[i * n + j] = semiAdd(a[i], b[j]);
    }
}
"""

# Compile kernel
kernel = cp.RawKernel(cuda_source, "semiAdd2DKernel")

# Output 2D array
out = cp.empty((n, n), dtype=cp.float16)

# Kernel launch params
threads_per_block = (16, 16)  # 256 threads/block (good balance)
blocks_per_grid = (
    (n + threads_per_block[0] - 1) // threads_per_block[0],
    (n + threads_per_block[1] - 1) // threads_per_block[1],
)

# Launch kernel
kernel(blocks_per_grid, threads_per_block, (A, B, out, n))

print(out)

# %%
