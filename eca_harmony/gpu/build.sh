#!/bin/sh
# Build libharmony_gpu.so. Needs the CUDA toolkit (nvcc, cuBLAS, cuSOLVER); set CUDA_HOME if it is not in /usr/local/cuda.
#
# Machine code is built for the GPUs in this machine (their compute capability, from nvidia-smi), or for the
# capabilities in ECA_HARMONY_CUDA_ARCH, e.g. "86" or "80 86 90". Without either it is built for 6.0.
# PTX for 6.0 is always included, so any GPU of capability 6.0 or later can run the library; a GPU without
# machine code of its own has the driver compile that PTX on first use (about 6 s, then cached in ~/.nv).
set -e
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
cd "$(dirname "$0")"
ARCHS=$(echo "${ECA_HARMONY_CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
        grep -E '^[0-9]+\.[0-9]+$' || true)}" | tr -d . | tr ', ' '\n\n' | grep -E '^[0-9]+$' | sort -un | tr '\n' ' ')
ARCHS=${ARCHS:-60}
GENCODE=""
for a in $ARCHS; do GENCODE="$GENCODE -gencode arch=compute_$a,code=sm_$a"; done
"$CUDA_HOME/bin/nvcc" -O3 -std=c++14 $GENCODE -gencode arch=compute_60,code=compute_60 \
    -shared -Xcompiler -fPIC,-fopenmp,-O3,-march=native \
    -o libharmony_gpu.so harmony_gpu.cu -L"$CUDA_HOME/lib64" -lcublas -lcusolver -lgomp \
    -Xlinker -rpath,"$CUDA_HOME/lib64"
echo "built libharmony_gpu.so: machine code for sm_$(echo $ARCHS | sed 's/ /, sm_/g'), PTX for compute_60"
