# %%
# testing cupy

import cupy as cp
import cupyx

rng = cp.random.default_rng(1)

global data_type
data_type = cp.float32


def load_products():
    print("\n********* NORMAL MULTIPLICATION METHOD *******\n")
    q = cp.array([[1.1111111111111111, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=data_type)
    q = cp.dot(q, q)
    print(f"Matrix q:\n{q.dtype}\n{q}")


data_type = cp.float16
load_products()

data_type = cp.float64
load_products()


# %%
