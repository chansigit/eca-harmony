#!/bin/sh
# Build libharmony_gpu.so. Needs the CUDA toolkit (nvcc, cuBLAS, cuSOLVER); set CUDA_HOME if it is not in /usr/local/cuda.
set -e
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
cd "$(dirname "$0")"
"$CUDA_HOME/bin/nvcc" -O3 -std=c++14 -arch=sm_60 -shared -Xcompiler -fPIC,-fopenmp,-O3,-march=native \
    -o libharmony_gpu.so harmony_gpu.cu -L"$CUDA_HOME/lib64" -lcublas -lcusolver -lgomp \
    -Xlinker -rpath,"$CUDA_HOME/lib64"
echo built libharmony_gpu.so
