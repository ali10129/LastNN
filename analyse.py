# %%
import matplotlib.pyplot as plt
import numpy as np


y = np.arange(4, 124, dtype=np.int8)
q = (y >> 2).astype(np.double)
q -= 15
q = 2**q
q *= 1.0 + ((y & 0x03).astype(np.double) / 4.0)

y2 = np.arange(8, 120, dtype=np.int8)
p = (y2 >> 3).astype(np.double)
p -= 7
p = 2**p
p *= 1.0 + ((y2 & 0x07).astype(np.double) / 8.0)

plt.plot(range(4, 4 + len(q)), q)
plt.plot(range(8, 8 + len(p)), p)
plt.yscale("log", base=2)  # Set y-axis to log scale with base 2
plt.grid(True, which="both")
plt.show()


# %%
