# %%

import numpy as np
import cupy as cp

import libs.NN as NN


NN.method_type = "semiMAC8"
NN.data_type = cp.float16

NN.init()

V = cp.zeros((6, 1), dtype=cp.float16)
M = cp.random.randint(0, 3, (6, 5)).astype(cp.float16)

print(M.dtype, V.dtype)
NN.iReduceM(V, M)

print(M)
print(V)

# %%

Ms = cp.random.randint(0, 3, (600, 500)).astype(cp.float16)
M = Ms.copy()
V_or_M = cp.random.randint(0, 3, (600, 1)).astype(cp.float16)

# print(M)
# print(V_or_M)

NN.iAddM(M, V_or_M)

print(cp.allclose(M, cp.add(Ms, V_or_M)))

# print(M)
# print(V_or_M)
# %%
