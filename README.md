# eca-harmony

[![Release](https://img.shields.io/github/v/release/chansigit/eca-harmony)](https://github.com/chansigit/eca-harmony/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/eca-harmony)](https://pypi.org/project/eca-harmony/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)
![Platform](https://img.shields.io/badge/platform-Linux%20x86--64-lightgrey)
![CUDA](https://img.shields.io/badge/CUDA-12-76b900)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Fast batch correction of single-cell data with Harmony, on the CPU and the GPU.**

eca-harmony takes a matrix of principal components and one batch label per
cell, and returns the corrected matrix. It implements the Harmony2 model (as
[brisc](https://github.com/briscverse/brisc) and harmonypy 2.x do), with a
CPU and a CUDA implementation. It was built for the ECA project and draws on
brisc and other projects.

```python
from eca_harmony import eharmonize                 # CPU
Z = eharmonize(PCs, batch_labels)

from eca_harmony.gpu import eharmonize_gpu         # GPU (CUDA)
Z = eharmonize_gpu(PCs, batch_labels)              # NumPy, CuPy or PyTorch arrays
```

## Highlights

- **Fast.** On five real datasets of 39,000 to 384,000 cells, the CPU version
  takes 26-137 ms, 19-34x less than harmonypy 2.1 and 4-7x less than brisc.
  The GPU version takes 6-17 ms, and 0.32 s for 10 million cells.
- **Small.** Peak memory is about half of brisc's. A 24 GB GPU corrects up to
  64 million cells in place.
- **Same results.** Integration metrics match brisc and rapids-singlecell
  within seed-to-seed noise.
- **Drop-in inputs.** Batch labels may be integers, strings or a pandas
  Categorical (`adata.obs['batch']`). GPU input may be a NumPy, CuPy or
  PyTorch array, on any GPU, and the output is the same kind of array.
- **Prebuilt wheels** for CPython 3.10-3.14 on Linux x86-64, with the CPU
  and the GPU part in one file.

## Contents

- [Installation](#installation)
- [Usage](#usage)
- [Performance](#performance)
- [How it works](#how-it-works)
- [Notes and limitations](#notes-and-limitations)
- [Development](#development)
- [Acknowledgements and licence](#acknowledgements-and-licence)

## Installation

From PyPI, as wheels for Linux x86-64 with the CPU and the GPU part:

```bash
pip install eca-harmony
pip install nvidia-cublas-cu12 nvidia-cusolver-cu12   # for the GPU part, unless CUDA 12 is installed
```

- **glibc 2.28 or later** (Rocky/RHEL 8+, Ubuntu 20.04+, Debian 11+): CPython 3.10 to 3.14.
- **glibc 2.17 to 2.27** (CentOS 7 and the like): CPython 3.10 to 3.13. pip picks these wheels
  by itself. Add `--prefer-binary` (`pip install --prefer-binary eca-harmony`): the newest
  NumPy has no wheel for glibc 2.17, and without it pip tries to compile NumPy from source
  instead of taking NumPy 2.2. These wheels give the same results as the others
  to within 1e-6 (see [Notes and limitations](#notes-and-limitations)).

The same files are on the [releases page](https://github.com/chansigit/eca-harmony/releases/latest).

**Requirements**

| | |
|---|---|
| CPU | AVX2 (the wheels are built for x86-64-v3: Intel Core and Xeon since Haswell, AMD since Zen). On an older CPU they stop with an illegal instruction; build from source there. |
| GPU (optional) | compute capability 6.0 or later, a driver for CUDA 12, and cuBLAS and cuSOLVER from the `nvidia-*-cu12` packages or a CUDA install |
| Python packages | NumPy and SciPy; CuPy or PyTorch only if you pass or request their arrays |

The wheels' GPU part has machine code for compute capability 6.0 to 9.0 and
PTX for later GPUs. It runs as fast as a build from source.

### Building from source

```bash
pip install .                         # CPU part: C++17 compiler, OpenMP, numpy, scipy, Cython>=3
ECA_HARMONY_MARCH= pip install .      # portable build, not tuned to this CPU
                                      # (still uses AVX-512 / AVX2 kernels where the CPU has them,
                                      # but not half precision, which needs F16C at build time:
                                      # ECA_HARMONY_MARCH=-march=x86-64-v3 keeps it, as the wheels do)

CUDA_HOME=/usr/local/cuda eca_harmony/gpu/build.sh     # GPU part: CUDA toolkit (nvcc, cuBLAS, cuSOLVER)
ECA_HARMONY_CUDA_ARCH="80 90" eca_harmony/gpu/build.sh  # for other GPUs than this machine's (compute capability)
```

`build.sh` builds the host code for this CPU, like `pip install .`
(`ECA_HARMONY_MARCH` applies there too). It builds machine code for the GPUs
it finds (via `nvidia-smi`), plus PTX that any GPU of compute capability 6.0
or later can run. A GPU without machine code of its own has the driver
compile that PTX on first use: about 6 s, after which the driver caches the
result in `~/.nv`. That code has no fused soft-assignment kernel (see
[How it works](#how-it-works)), which needs machine code for compute
capability 7.5 or later, so it runs somewhat slower.

## Usage

### CPU

```python
from eca_harmony import eharmonize

Z = eharmonize(PCs, batch_labels)                           # (cells, PCs) float32
Z, info = eharmonize(PCs, batch_labels, return_info=True)   # iterations, convergence, time per phase
eharmonize(PCs, batch_labels, out=PCs)                      # corrected in place: least memory
```

`PCs` may be float32 or float64. A C-ordered array (or a view that skips rows)
is read where it is, without a converted copy. `batch_labels` is one label per
cell of any type: integers, strings, or a pandas Categorical or categorical
Series (for example `adata.obs['batch']`), whose codes are used as they are.
With `out=PCs` (a C-contiguous float32 array) no second cells x PCs array is
allocated.

With AnnData:

```python
adata.obsm['X_pca_harmony'] = eharmonize(adata.obsm['X_pca'], adata.obs['batch'])
```

### GPU

```python
from eca_harmony.gpu import eharmonize_gpu, warmup

warmup()                                    # optional: pay the CUDA start-up cost up front
Z = eharmonize_gpu(PCs, batch_labels)       # returns the same kind of array as the input

import cupy as cp
X = cp.asarray(PCs)
eharmonize_gpu(X, batch_labels, out=X)      # corrected in place on the GPU: least memory
```

- An input that is already on the GPU never passes through host memory. Host
  input and output go through small pinned buffers (at most 64 MiB).
- With a GPU output the call returns before the computation has finished, as
  CuPy and PyTorch operations do. Synchronize before timing it yourself.
- The work is queued on the default stream of the GPU the arrays are on.
  Called from another CuPy or PyTorch stream on that GPU, it first waits for
  what is queued there, and that stream then waits for the result, without
  blocking the host.
- The arrays need not be on the current device, and the current device is the
  same after the call.

### C entry (without Python)

For services that are not written in Python, the CPU implementation is also a
plain C library, `libeca_harmony.so`, with one header (`eca_harmony.h`). The
wheels carry both next to the Python module (since 0.2.8); from a checkout,
`build_capi.sh` builds them:

```bash
python -c "import eca_harmony, os; print(os.path.dirname(eca_harmony.__file__))"   # the wheel's copy is here
bash build_capi.sh            # -> build/capi/libeca_harmony.so and eca_harmony.h
```

```c
eca_harmony_params p;
eca_harmony_defaults(&p);                    // the defaults of eharmonize
int32_t info[4];                             // iterations, converged, k-means iterations, float16 used
char err[256];
if (eca_harmony_run(X, n, d, batch, num_batches, &p, threads, out, info, err, sizeof err)) puts(err);
```

- `batch` holds codes 0..B-1 (`eharmonize` numbers its labels in sorted
  order). The parameters are those of `eharmonize`.
- It is the same code as the Python function (`core.cpp`; `fast.pyx` only
  unpacks its arguments and calls it), so for the same input, built by the
  same compiler for the same `-march`, both give the same bits
  (`tests/test_capi.py`).
- It needs Linux on an x86-64-v3 CPU (AVX2, FMA, F16C, BMI2, LZCNT, MOVBE;
  `eca_harmony_init()` says if the CPU will do) and OpenMP's runtime; no
  Python, no BLAS. The wheel's copy takes OpenMP's runtime from
  `eca_harmony.libs/` beside the package, so keep the two directories together
  when copying it elsewhere.
- It always runs the kernels written for the CPU (see
  [CPU kernels](#cpu-kernels)). Where `eharmonize` runs the BLAS instead (the glibc
  2.17 wheels on CentOS 7), the two differ in the last digits.

### Main parameters

Both functions take the same parameters with the same defaults.

| parameter | default | meaning |
|---|---|---|
| `theta` | 2 | weight of the diversity penalty; larger mixes batches harder |
| `sigma` | 0.1 | bandwidth of the soft clustering |
| `alpha` | 0.2 | ridge penalty factor: `lambda = alpha * E[batch, cluster]` (Harmony2's dynamic lambda) |
| `tau` | 0 | if positive, discounts `theta` for small batches |
| `num_clusters` | `min(100, cells / 30)` | number of clusters |
| `max_iterations` | 10 | maximum number of Harmony iterations |
| `tolerance` | 0.01 | converged when the objective decreases by less than this, relatively |
| `max_clustering_iterations` | 2 | clustering passes per Harmony iteration (at least 2) |
| `block_proportion` | 0.1 | fraction of the cells updated at a time |
| `precision` | `'auto'` | `'half'`, `'float32'` or `'auto'`; see below |
| `kmeans_epochs` | 2 | passes of e-means for the initial centroids; 0 = Lloyd's k-means |
| `seed` | 0 | random seed |

The docstrings of `eharmonize` and `eharmonize_gpu` describe every parameter.

### Half-precision storage

The large working arrays are stored as float16 by default:
- the normalised PCs in block order;
- on the CPU, also a copy of the PCs;
- on the GPU, also the soft assignments of the block being updated.

The arithmetic accumulates in float32, and the output is computed from the
float32 input.

| | CPU | GPU |
|---|---|---|
| speed | same as float32 (within 3%) | 39-43% less time (dkd: 17%) |
| working memory per cell (50 PCs, 100 clusters) | 208 bytes (float32: 408) | about 160 bytes (float32: 300) |
| needs | F16C (any x86-64 with AVX2) | tensor cores (RTX 20 series and later) |

The result array (200 bytes per cell) comes on top unless the input is
corrected in place.

`precision='auto'` uses half precision where the hardware supports it. It
falls back to float32 otherwise, and also for PCs of magnitude 16384 or more,
which float16 cannot hold with room to spare (`precision='half'` refuses
them).

On the GPU the result differs from float32's by 0.3-3.9%, against 2.8-6.7%
between two seeds (float32, seeds 0 and 1). The integration metrics do not
change.

## Performance

The Harmony step only: 50 PCs, 100 clusters, every method's default settings
and convergence test (eca needs 3 to 5 iterations, harmonypy 5 to 7; on
mouse_pancreas_atlas harmonypy often stops at its limit of 10). Machine:
i9-10900X (10 cores) and an RTX 3090 (24 GB). How these were measured is
[below](#how-these-were-measured).

### Time on real data

| dataset | cells | batches | harmonypy 2.1 | brisc | **eca (CPU)** | **eca (GPU)** | rapids-singlecell 0.19 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dkd | 39k | 11 | 0.81 s | 173 ms | **26 ms** | **5.7 ms** | 34 ms |
| gtex_v9 | 208k | 53 | 1.68 s | 550 ms | **89 ms** | **12.5 ms** | 72 ms |
| hypomap | 384k | 29 | 3.75 s | 860 ms | **137 ms** | **16.7 ms** | 97 ms |
| immune_cell_atlas | 325k | 12 | 2.53 s | 513 ms | **99 ms** | **11.8 ms** | 78 ms |
| mouse_pancreas_atlas | 291k | 56 | 3.93 s | 503 ms | **116 ms** | **14.0 ms** | 76 ms |

### Peak memory on real data (input not counted)

These are host memory for the CPU methods and GPU memory for the GPU methods.
- The CPU figure includes the result array, which is the same size as the
  input. With `out=PCs` (correction in place) it is 74 MiB on hypomap.
- The GPU figure also includes the result array. Both GPU columns come from
  the same script.

| dataset | input | brisc | **eca (CPU)** | **eca (GPU)** | rapids-singlecell |
|---|---:|---:|---:|---:|---:|
| dkd | 7 MiB | 47 MiB | **25 MiB** | **42 MiB** | 38 MiB |
| gtex_v9 | 40 MiB | 182 MiB | **98 MiB** | **124 MiB** | 174 MiB |
| hypomap | 73 MiB | 306 MiB | **169 MiB** | **184 MiB** | 308 MiB |
| immune_cell_atlas | 62 MiB | 269 MiB | **145 MiB** | **158 MiB** | 260 MiB |
| mouse_pancreas_atlas | 55 MiB | 245 MiB | **132 MiB** | **156 MiB** | 242 MiB |

### Large inputs (synthetic data)

| cells | brisc | **eca (CPU)** | **eca (GPU)** | rapids-singlecell |
|---|---:|---:|---:|---:|
| 1M | 2.72 s | **0.35 s** | **0.05 s** | 0.18 s |
| 10M | 25.1 s | **3.3 s** | **0.32 s** | 0.72 s |
| 24M | | | **1.0 s** | |
| 40M | | | **1.4 s** | |
| 64M | | | **2.2 s** | |

A 24 GB card takes up to 64M cells, corrected in place on the GPU with
21.8 GB in use. 40M cells take 13.9 GB.

### Integration quality

Batch mixing / cell-type purity / macro-averaged purity, mean over 5 seeds:

| dataset | harmonypy 2.1 | brisc | **eca (CPU)** | rapids-singlecell |
|---|---|---|---|---|
| dkd | 0.643 / 0.944 / 0.885 | 0.641 / 0.944 / 0.884 | 0.642 / 0.944 / 0.886 | 0.643 / 0.944 / 0.888 |
| gtex_v9 | 0.531 / 0.767 / 0.472 | 0.527 / 0.772 / 0.478 | 0.527 / 0.772 / 0.478 | 0.527 / 0.772 / 0.478 |
| hypomap | 0.511 / 0.973 / 0.791 | 0.509 / 0.972 / 0.787 | 0.509 / 0.974 / 0.798 | 0.509 / 0.974 / 0.795 |
| immune_cell_atlas | 0.489 / 0.780 / 0.659 | 0.480 / 0.783 / 0.662 | 0.482 / 0.783 / 0.662 | 0.481 / 0.783 / 0.662 |
| mouse_pancreas_atlas | 0.515 / 0.971 / 0.833 | 0.514 / 0.979 / 0.866 | 0.514 / 0.979 / 0.866 | 0.514 / 0.979 / 0.858 |

- **brisc, eca and rapids-singlecell** agree within seed-to-seed noise:
  standard deviations are up to 0.002 for mixing and purity, and 0.009 for
  macro-averaged purity.
- **The exception is hypomap.** There eca's purity is 0.002 above brisc's and
  its macro-averaged purity 0.011 above (rapids-singlecell: 0.002 and 0.008).
- **harmonypy** mixes slightly more and keeps slightly less purity on gtex_v9
  and immune_cell_atlas. On mouse_pancreas_atlas it stopped at 10 iterations
  without converging for 3 of the 5 seeds.
- **The GPU version's** figures are within 0.007 of the CPU version's.

### How these were measured

- **Timing.** Time is the best of the calls after the first one in a process.
  Each run had its own process, and no two ran at once. The first GPU call
  takes about 0.16 s more (CUDA start-up).
- **No host-GPU transfer.** The GPU methods take and return CuPy arrays, so
  host-to-GPU transfer is not included.
- **rapids-singlecell** is version 0.19.0rc2 (the `rapids-singlecell-cu12`
  wheel, with machine code for this GPU), with its default settings: float32,
  4 clustering passes per iteration on 5% blocks.
  - eca with those settings takes 11.4, 24.8, 32.8, 18.4 and 19.3 ms on the
    five datasets, 79 ms at 1M cells and 414 ms at 10M.
  - rapids-singlecell's `bfloat16=True` is no faster here.
  - Its first call in a new environment takes about 12 s (kernel compilation,
    then cached).
  - At 24M cells (not in place) eca takes 0.75 s and 8.5 GB of GPU memory
    besides the input, rapids-singlecell 1.69 s and 18.7 GB.
- **brisc** is the brisc implementation kept in this repository
  (`eca_harmony._brisc`, 20 threads), not a call through the brisc package's
  `SingleCell` interface.
- **Labels.** The PCs, batch labels and cell-type labels of the real datasets
  come from the datasets themselves. The batch labels are each dataset's
  `batch_refined` column:
  - hypomap: the original `Batch_ID` (29 batches). Its `batch` column puts 92%
    of the cells in one batch, "pooled".
  - gtex_v9: donor and sample preparation (53 batches).
  - the other three: the same as their `batch` column.
- **Metrics.** They are 30-nearest-neighbour statistics on 30,000 sampled
  cells, not a standard benchmark such as scIB.
- **Synthetic inputs.** Inputs of 1M cells and more are the hypomap PCs
  resampled with noise and extra batch shifts (580 batches). They show speed
  and memory, not integration quality on a real atlas of that size. The 24M,
  40M and 64M times are first calls, in place.
- **harmonypy.** The time is from one call per dataset; its memory was not
  measured.
- **GPU clock.** This card clocks down when warm; GPU times vary by about 10%.
- **CPU kernels.** The CPU times use the AVX-512 kernels (see
  [How it works](#how-it-works)), which this machine has. Without them (the
  BLAS and a compiled loop) the same code takes 17-50% longer here.
- **Label types.** The batch labels were integers. Strings cost 2-18 ms more
  at 400,000 cells, a pandas Categorical 1 ms.

The scripts to repeat the GPU comparison on another machine are in
[`benchmarks/`](benchmarks/README.md).

## How it works

### Memory access and work

- **Memory is read in order.** The cells are physically reordered into random
  blocks, each sorted by batch, so every pass reads and writes sequentially
  instead of fetching one random row per cell.
- **No repeated work.** The diversity penalty is computed once per block, and
  each iteration starts from the previous one's centroids and counts.
- **Centroids are updated after every block**, so an iteration needs 2
  clustering passes rather than 4.
- **The soft assignments are never stored.** The cells x clusters matrix is
  the largest array of Harmony. Only a piece of it exists at a time (a chunk
  in cache on the CPU, one block on the GPU) while its sums are taken.
  - The correction is applied to that piece where it is: the ridge regression
    is fitted on the sums of one clustering pass and applied to the soft
    assignments of the next.
  - No pass writes the matrix out or reads it back.
  - The first, penalty-free pass only visits enough blocks to estimate the
    cluster sizes.

### CPU kernels

On x86-64 Linux the inner loop uses kernels written for it
(`gemm_kernels.h`) instead of the BLAS and a compiled loop. That loop is three
matrix products on narrow shapes, and the softmax with its 100 exponentials
per cell, which costs more than any of the products.
- With AVX-512 the kernels make the whole run 17-50% faster, with AVX2 only
  13-20%.
- The choice is made at run time: one build takes the AVX-512 kernels where
  the CPU has them and the AVX2 ones elsewhere.
- Other machines, and CPUs without AVX2 (with a build from source), use the
  BLAS that SciPy ships. So do the glibc 2.17 wheels on a system whose libgcc
  is older than FMA (CentOS 7's 4.8.5): their extension asks it what the CPU
  has. `eca_harmony.fast.kernel_level()` says what is used (2: AVX-512, 1:
  AVX2, 0: the BLAS).
- `ECA_HARMONY_KERNELS=blas` (or `avx2`) overrides the choice.

### Initialisation and labels

- **Initial centroids from e-means.** The clustering starts from
  [e-means](https://arxiv.org/abs/2611.09501) (mini-batch k-means with
  moving-average centroids) on a sample of 500 cells per cluster.
  - Two passes end 1.1-1.3% below the loss of Lloyd's k-means stopped at its
    tolerance. They take half the time on the CPU and the same time on the
    GPU.
  - The batch is four times the paper's batch law, because on a sample this
    small a step has a fixed cost.
  - Harmony itself needs the same number of iterations either way.
- **The labels are not sorted.** Turning string batch labels into codes by
  sorting them (`np.unique`) takes 0.2 s for the object strings of 400,000
  cells. That is more than the rest of the CPU run and several times the GPU
  run. A hash table does it in 2-18 ms, and a pandas Categorical's codes are
  used as they are.

### GPU

- **The whole pipeline runs on the GPU:** ordering, k-means, clustering and
  correction. The matrix products use cuBLAS and the tensor cores.
- **One batched call per block.** The block order is laid out so that every
  128 rows hold cells of one batch. This turns the per-batch products of the
  correction into one batched call for all the batches of a block.
- **A fused soft-assignment kernel.** In half precision a single kernel turns
  a block's PCs into its soft assignments. Each warp:
  1. takes 16 cells at a time;
  2. multiplies them with the centroids on the tensor cores;
  3. does the softmax on the products in registers;
  4. writes the result out once and adds it up per cluster.

  Before, cuBLAS wrote the products out as half precision and a softmax kernel
  read them back. On a block of hypomap's size (38,000 cells, 50 PCs, 100
  clusters):
  - the kernel takes 29 µs instead of 62 µs for the two;
  - a whole hypomap run takes 14% less time;
  - the soft assignments are 6 times closer to a double-precision computation,
    because the products are no longer rounded to half precision before the
    softmax.

  In float32, with more than 128 clusters or PCs, or on compute capability
  7.0, the product and the softmax stay separate kernels.

## Notes and limitations

- **Repeatability.** The CPU version gives identical results for a given seed,
  whatever the number of threads (since 0.2.7). Each block of cells is cut
  into at most 64 groups of equal size that do not depend on the number of
  threads; each group's sums are taken in order and the groups' sums are added
  in order. Before 0.2.7 the sums were taken per thread, and another number of
  threads gave results a few float32 ulps apart. This costs 0-9% of the time
  at 439,891 cells (4 to 16 threads) and 15-27% at 50,000 cells (0.01-0.02 s).
  0.2.7's CPU results differ from 0.2.6's by 9e-8 to 2.3e-6 (relative; another
  seed: 2e-2 to 5e-2); 0.2.8's are 0.2.7's, bit for bit (either set of wheels,
  on the same CPU). Two GPU runs with the same seed differ by about 2e-5 to
  5e-5 (half) or 1e-7 (float32).
- **Nearly the same CPU results on every CPU model and with both wheels
  (since 0.2.6).** The steps whose rounding used to depend on the CPU model or the
  compiler (a reciprocal square root, the row norms, and e-means' centroid
  norms and updates) are computed in double. The k-means initialisation
  enlarges last-bit differences, so before 0.2.6 the same wheel gave results
  up to 1e-2 apart on an Intel and an AMD CPU, and the glibc 2.17 wheels
  (gcc 10) differed as much from the others (gcc 14). (One difference between
  the two sets is kept on purpose: gcc 10 fused the multiplication into the
  addition in a centroid's sum of squares, and the glibc 2.17 wheels are still
  built that way, `ECA_HARMONY_FUSED_SUMS=1`, so that their results do not
  change.) Now, across an Intel
  Xeon Gold 5118 and an AMD EPYC 8224P with both wheels, the embeddings
  differ by at most 8e-7 (relative; seeds 0 and 1, float32 and half), at the
  same speed; an AVX2-only CPU (AMD EPYC 7502P), which runs the AVX2 kernels
  instead of the AVX-512 ones, is within 1.2e-6 of them. 0.2.6's CPU results
  differ once from 0.2.5's:

  | input | 0.2.6 against 0.2.5 | another seed |
  |---|---|---|
  | 7,652 cells, 2 iterations | 6e-3 to 1.2e-2 | 5e-2 |
  | 50,000 cells | 2e-7 to 2e-5 | 3.5e-2 |
  | 439,891 cells | 5e-7 to 3e-4 | 2.3e-2 |

  The GPU version is unchanged. The speed figures for the AVX2 kernels come
  from an AVX-512 CPU with the build restricted to Haswell instructions. The
  test suite passes on AVX2-only CPUs.
- **Threads.** `num_threads=-1` (the default) takes the CPUs of the
  process's affinity mask (one thread per physical core below two million
  cells). When the threads are as many as those CPUs, each is pinned to one
  CPU for the iterations and released afterwards; unpinned threads were
  sometimes up to 9 times slower on a busy node. With `OMP_PROC_BIND` set,
  OpenMP binds the importing thread to one CPU; eca-harmony puts the mask
  back after loading, but it cannot when an OpenMP library loaded earlier
  (such as a NumPy built against an OpenMP OpenBLAS) has already narrowed it.
  Leave `OMP_PROC_BIND` unset in that case.
- **One batch variable only.** To correct for several variables at once use
  rapids-singlecell or the original Harmony.
- **The correction is fitted one pass early.** The ridge regression uses the
  soft assignments of the pass before the last and is applied to those of
  the last pass. This is why an iteration needs at least two passes, and
  convergence is tested one pass before the end of an iteration. It was
  compared with fitting and applying on the same pass, on the CPU version:
  - the embedding differs by 0.05-1.9%, where another seed changes it by
    0.5-4.7%;
  - the integration metrics agree within their seed-to-seed spread;
  - the number of iterations is the same on most runs, and one more or one
    fewer on some.
- **Not bit-identical to brisc.** The difference is about that of another
  seed: the random numbers, the initialisation and the order of the updates
  differ.
- **GPU state.** The library keeps global state and runs one call at a time,
  on one GPU at a time.
  - Buffers are kept between calls; `free_gpu_memory()` releases them.
  - `device=` (or the arrays' own GPU) selects the card. This has been tested
    on machines with two GPUs.
- **Experimental PCA.** `eca_harmony.gpu.pca_gpu` is a chunked GPU PCA; treat
  it as experimental.

## Development

```bash
pip install pytest harmonypy
pytest tests
```

`tests/test_capi.py` (the C entry against `eharmonize`, bit for bit) runs when
`build/capi/libeca_harmony.so` is there: `bash build_capi.sh`, with the Python
extension built for the same target (`ECA_HARMONY_MARCH=-march=x86-64-v3 pip install -e .`).

The GPU tests are skipped when the GPU library is not built or there is no
GPU. The tests with CuPy or PyTorch arrays run when those packages are
installed, and the tests across two GPUs when there are two.

## Acknowledgements and licence

- The k-means and the Harmony implementation used internally as the reference
  come from [brisc](https://github.com/briscverse/brisc) (MIT licence,
  © Michael Wainberg and Keon Arbabi). The upstream commit is recorded in
  `UPSTREAM_COMMIT`; synced through 2026-12-02.
- The algorithm is [Harmony](https://github.com/immunogenomics/harmony)
  (Korsunsky et al., *Nature Methods* 16, 1289-1296, 2019), in its Harmony2
  form.
- eca-harmony is released under the MIT licence; see [`LICENSE`](LICENSE).
