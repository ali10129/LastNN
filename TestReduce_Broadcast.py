# %%

import numpy as np
import cupy as cp

import libs.NN as NN


NN.method_type = "semiMAC8"
NN.data_type = cp.float16

NN.init()
rng = cp.random.default_rng(1)
V = rng.random((1, 60), dtype=cp.float16)
M = rng.random((1, 60), dtype=cp.float16)
V = cp.ones((1, 60), dtype=cp.float16)
M = cp.ones((1, 60), dtype=cp.float16)
V_ = V.copy()
M_ = M.copy()
V__ = V.copy()
M__ = M.copy()

print(M.dtype, V.dtype)
NN.iReduceM(V, M)
V_ += cp.sum(M_, axis=0, keepdims=True, dtype=cp.float16)

print(cp.allclose(V, V_, rtol=0.1, atol=1e-1))
print(cp.allclose(V, V__ + M__, rtol=0.1, atol=1e-1))


print(V)
print(V_)
print(V__ + M__)

# %%

# Ms = cp.random.randint(0, 3, (600, 500)).astype(cp.float16)
# M = Ms.copy()
# V_or_M = cp.random.randint(0, 3, (600, 1)).astype(cp.float16)

# # print(M)
# # print(V_or_M)

# NN.iAddM(M, V_or_M)

# print(cp.allclose(M, cp.add(Ms, V_or_M)))

# print(M)
# print(V_or_M)
# %%
