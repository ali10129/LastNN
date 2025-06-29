#!/bin/bash

for file in *.cu; do
	echo "Compiling $file ..."
	/usr/local/cuda/bin/nvcc -c "$file" \
		-Xcompiler "-Wall -Wextra -Wconversion -Wfloat-equal -Wdouble-promotion -Wsign-conversion" \
		-Wno-deprecated-gpu-targets \
		-arch=sm_75 \
		-std=c++14 \
		-lineinfo \
		-DTILE_DIM=32 \
		-o /dev/null

	if [ $? -ne 0 ]; then
		echo "Compilation failed for $file"
		exit 1
	fi
done

echo "All files compiled successfully."
