with open("./libs/semiMul32.cu", "r") as cuda_file:
    semiMul32 = cuda_file.read()

with open("./libs/semiMul16.cu", "r") as cuda_file:
    semiMul16 = cuda_file.read()

with open("./libs/semiMul8.cu", "r") as cuda_file:
    semiMul8 = cuda_file.read()

with open("./libs/semiMAC8.cu", "r") as cuda_file:
    semiMAC8 = cuda_file.read()

with open("./libs/semiMAC8++.cu", "r") as cuda_file:
    semiMAC8__ = cuda_file.read()
