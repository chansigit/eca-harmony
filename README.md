# eca-harmony

A fast Harmony implementation built for the ECA project, drawing on brisc and
other projects.

It takes a matrix of principal components and one batch label per cell and
returns the corrected matrix. The model is Harmony2 (the same as
[brisc](https://github.com/briscverse/brisc) and harmonypy 2.x), in a CPU and
a GPU implementation.

```python
from eca_harmony import eharmonize                 # CPU
Z = eharmonize(PCs, batch_labels)

from eca_harmony.gpu import eharmonize_gpu         # GPU (CUDA)
Z = eharmonize_gpu(PCs, batch_labels)              # NumPy, CuPy or PyTorch arrays
```

## Performance

The Harmony step only: 50 PCs, 100 clusters, every method's default settings
and convergence test (eca needs 3 to 5 iterations, harmonypy 5 to 7; on
mouse_pancreas_atlas harmonypy often stops at its limit of 10). Machine:
i9-10900X (10 cores) and an RTX 3090 (24 GB).

### Real data: time

| dataset | cells | batches | harmonypy 2.1 | brisc | **eca (CPU)** | **eca (GPU)** | rapids-singlecell 0.19 |
|---|---|---|---|---|---|---|---|
| dkd | 39k | 11 | 0.81 s | 173 ms | **26 ms** | **5.7 ms** | 34 ms |
| gtex_v9 | 208k | 53 | 1.68 s | 550 ms | **89 ms** | **12.5 ms** | 72 ms |
| hypomap | 384k | 29 | 3.75 s | 860 ms | **137 ms** | **16.7 ms** | 97 ms |
| immune_cell_atlas | 325k | 12 | 2.53 s | 513 ms | **99 ms** | **11.8 ms** | 78 ms |
| mouse_pancreas_atlas | 291k | 56 | 3.93 s | 503 ms | **116 ms** | **14.0 ms** | 76 ms |

### Real data: peak memory (input not counted)

Host memory for the CPU methods, GPU memory for the GPU methods. The CPU
figure includes the result array (the same size as the input); with
`out=PCs` (correction in place) it is 74 MiB on hypomap. The GPU figure
likewise includes the result array; both GPU columns come from the same
script.

| dataset | input | brisc | **eca (CPU)** | **eca (GPU)** | rapids-singlecell |
|---|---|---|---|---|---|
| dkd | 7 MiB | 47 MiB | **25 MiB** | **42 MiB** | 38 MiB |
| gtex_v9 | 40 MiB | 182 MiB | **98 MiB** | **124 MiB** | 174 MiB |
| hypomap | 73 MiB | 306 MiB | **169 MiB** | **184 MiB** | 308 MiB |
| immune_cell_atlas | 62 MiB | 269 MiB | **145 MiB** | **158 MiB** | 260 MiB |
| mouse_pancreas_atlas | 55 MiB | 245 MiB | **132 MiB** | **156 MiB** | 242 MiB |

### Large inputs (synthetic data)

| cells | brisc | **eca (CPU)** | **eca (GPU)** | rapids-singlecell |
|---|---|---|---|---|
| 1M | 2.72 s | **0.35 s** | **0.05 s** | 0.18 s |
| 10M | 25.1 s | **3.3 s** | **0.32 s** | 0.72 s |
| 24M | | | **1.0 s** | |
| 40M | | | **1.4 s** | |
| 64M | | | **2.2 s** | |

A 24 GB card takes up to 64M cells (corrected in place on the GPU, 21.8 GB in
use; 40M cells take 13.9 GB).

### Integration quality

Batch mixing / cell-type purity / macro-averaged purity, mean over 5 seeds:

| dataset | harmonypy 2.1 | brisc | **eca (CPU)** | rapids-singlecell |
|---|---|---|---|---|
| dkd | 0.643 / 0.944 / 0.885 | 0.641 / 0.944 / 0.884 | 0.642 / 0.944 / 0.886 | 0.643 / 0.944 / 0.888 |
| gtex_v9 | 0.531 / 0.767 / 0.472 | 0.527 / 0.772 / 0.478 | 0.527 / 0.772 / 0.478 | 0.527 / 0.772 / 0.478 |
| hypomap | 0.511 / 0.973 / 0.791 | 0.509 / 0.972 / 0.787 | 0.509 / 0.974 / 0.798 | 0.509 / 0.974 / 0.795 |
| immune_cell_atlas | 0.489 / 0.780 / 0.659 | 0.480 / 0.783 / 0.662 | 0.482 / 0.783 / 0.662 | 0.481 / 0.783 / 0.662 |
| mouse_pancreas_atlas | 0.515 / 0.971 / 0.833 | 0.514 / 0.979 / 0.866 | 0.514 / 0.979 / 0.866 | 0.514 / 0.979 / 0.858 |

brisc, eca and rapids-singlecell agree to within seed-to-seed noise (standard
deviations up to 0.002 for mixing and purity, 0.009 for macro-averaged
purity), except on hypomap, where eca's purity and macro-averaged purity are
0.002 and 0.011 above brisc's (rapids-singlecell's 0.002 and 0.008). harmonypy
mixes slightly more and keeps slightly less purity on gtex_v9 and
immune_cell_atlas; on mouse_pancreas_atlas it stopped at 10 iterations
without converging for 3 of the 5 seeds. The GPU version's figures are
within 0.007 of the CPU version's.

### How these were measured

- Time is the best of the calls after the first one in a process; one process
  per run, never two at once. The first GPU call takes about 0.16 s more
  (CUDA start-up).
- The GPU methods take and return CuPy arrays, so host-to-GPU transfer is not
  included.
- rapids-singlecell is version 0.19.0rc2 (the `rapids-singlecell-cu12` wheel,
  with machine code for this GPU), with its default settings: float32, 4
  clustering passes per iteration on 5% blocks. eca with those settings takes
  11.4, 24.8, 32.8, 18.4 and 19.3 ms on the five datasets, 79 ms at 1M cells
  and 414 ms at 10M; rapids-singlecell's `bfloat16=True` is no faster here.
  Its first call in a new environment takes about 12 s (kernel compilation,
  then cached). At 24M cells (not in place) eca takes 0.75 s and 8.5 GB of
  GPU memory besides the input, rapids-singlecell 1.69 s and 18.7 GB.
- "brisc" is the brisc implementation kept in this repository
  (`eca_harmony._brisc`, 20 threads), not a call through the brisc package's
  `SingleCell` interface.
- The PCs, batch labels and cell-type labels of the real datasets come from
  the datasets themselves. The batch labels are each dataset's
  `batch_refined` column: for hypomap the original `Batch_ID` (29 batches;
  its `batch` column puts 92% of the cells in one batch, "pooled"), for
  gtex_v9 donor and sample preparation (53 batches); for the other three it
  is the same as their `batch` column.
- The metrics are 30-nearest-neighbour statistics on 30,000 sampled cells,
  not a standard benchmark such as scIB.
- Inputs of 1M cells and more are the hypomap PCs resampled with noise and
  extra batch shifts (580 batches). They show speed and memory, not
  integration quality on a real atlas of that size. The 24M, 40M and 64M times
  are first calls, in place.
- harmonypy's time is from one call per dataset; its memory was not
  measured.
- This card clocks down when warm; GPU times vary by about 10%.
- The CPU times use the AVX-512 kernels (see "Why it is fast"), which this
  machine has. Without them (the BLAS and a compiled loop) the same code
  takes 17-50% longer here.
- The batch labels were integers. Strings cost 2-18 ms more at 400,000
  cells, a pandas Categorical 1 ms.

## Install

Each release has wheels for Linux x86-64 (CPython 3.10 to 3.14, glibc 2.28
or later) with the CPU and the GPU part; pick the file for your Python on the
[releases page](https://github.com/chansigit/eca-harmony/releases/latest).
They need a CPU with AVX2 (they are built for x86-64-v3: Intel Core and Xeon
since Haswell, AMD since Zen) and stop with an illegal instruction on an
older one; build from source there.

```bash
pip install https://github.com/chansigit/eca-harmony/releases/download/v0.2.5/eca_harmony-0.2.5-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
pip install nvidia-cublas-cu12 nvidia-cusolver-cu12   # for the GPU part, unless CUDA 12 is installed
```

The wheels' GPU part has machine code for compute capability 6.0 to 9.0 and
needs a driver for CUDA 12; cuBLAS and cuSOLVER come from the `nvidia-*-cu12`
packages or a CUDA install. Here they run as fast as a build from source.

To build from source instead:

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
(`ECA_HARMONY_MARCH` applies there too), and machine code for the GPUs it
finds (via `nvidia-smi`), plus PTX that any GPU of compute capability 6.0 or
later can run. A GPU without machine code of its own has the driver compile
that PTX on first use: about 6 s here, after which the driver caches the
result in `~/.nv`. That code has no fused soft-assignment kernel (see "Why it
is fast"), which needs machine code for compute capability 7.5 or later, so
it runs somewhat slower.

At run time the GPU part needs only NumPy; CuPy or PyTorch only if you pass or
request their arrays.

## Usage

### CPU

```python
from eca_harmony import eharmonize

Z = eharmonize(PCs, batch_labels)                           # (cells, PCs) float32
Z, info = eharmonize(PCs, batch_labels, return_info=True)   # iterations, convergence, time per phase
eharmonize(PCs, batch_labels, out=PCs)                      # corrected in place: least memory
```

`PCs` may be float32 or float64; a C-ordered array (or a view that skips rows)
is read where it is, without a converted copy. `batch_labels` is one label
per cell of any type: integers, strings, or a pandas Categorical /
categorical Series (for example `adata.obs['batch']`), whose codes are used
as they are. With `out=PCs` (a C-contiguous float32 array) no second
cells x PCs array is allocated.

### GPU

```python
from eca_harmony.gpu import eharmonize_gpu, warmup

warmup()                                    # optional: pay the CUDA start-up cost up front
Z = eharmonize_gpu(PCs, batch_labels)       # returns the same kind of array as the input

import cupy as cp
X = cp.asarray(PCs)
eharmonize_gpu(X, batch_labels, out=X)      # corrected in place on the GPU: least memory
```

An input that is already on the GPU never passes through host memory. With a
GPU output the call returns before the computation has finished (as CuPy and
PyTorch operations do); synchronize before timing it yourself. The work is
queued on the default stream of the GPU the arrays are on; called from another
CuPy or PyTorch stream on that GPU, it first waits for what is queued there,
and that stream then waits for the result, without blocking the host. The
arrays need not be on the current device, and the current device is the same
after the call.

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

## Half-precision storage

The large working arrays are stored as float16 by default: the normalised
PCs in block order, and with them on the CPU a copy of the PCs, on the GPU
the soft assignments of the block being updated. The arithmetic accumulates
in float32, and the output is computed from the float32 input.

| | CPU | GPU |
|---|---|---|
| speed | same as float32 (within 3%) | 39-43% less time (dkd: 17%) |
| working memory per cell (50 PCs, 100 clusters) | 208 bytes (float32: 408) | about 160 bytes (float32: 300) |
| needs | F16C (any x86-64 with AVX2) | tensor cores (RTX 20 series and later) |

The result array (200 bytes per cell) comes on top unless the input is
corrected in place. `precision='auto'` uses half precision where the
hardware supports it and falls back to float32 otherwise, and also for PCs
of magnitude 16384 or more, which float16 cannot hold with room to spare
(`precision='half'` refuses them). On the GPU the
result differs from float32's by 0.3-3.9%, against 2.8-6.7% between two seeds
(float32, seeds 0 and 1); the integration metrics do not change.

## Why it is fast

- **Memory is read in order.** The cells are physically reordered into random
  blocks, each sorted by batch, so every pass reads and writes sequentially
  instead of fetching one random row per cell.
- **No repeated work.** The diversity penalty is computed once per block, and
  each iteration starts from the previous one's centroids and counts.
- **Centroids are updated after every block**, so an iteration needs 2
  clustering passes rather than 4.
- **The soft assignments are never stored.** The cells x clusters matrix is
  the largest array of Harmony. Here only a piece of it exists at a time (a
  chunk in cache on the CPU, one block on the GPU) while its sums are taken,
  and the correction is applied to it there: the ridge regression is fitted
  on the sums of one clustering pass and applied to the soft assignments of
  the next. No pass writes that matrix out or reads it back, and the first,
  penalty-free pass only visits enough blocks to estimate the cluster sizes.
- **Hand-written kernels (CPU).** On x86-64 Linux the inner loop (three matrix
  products on narrow shapes, and the softmax with its 100 exponentials per
  cell, which costs more than any of the products) uses kernels written for
  it (`gemm_kernels.h`) instead of the BLAS and a compiled loop. With AVX-512
  that is 17-50% faster end to end, with AVX2 only 13-20%. The choice is
  made at run time: one build takes the AVX-512 kernels where the CPU has them
  and the AVX2 ones elsewhere; other machines, and CPUs without AVX2 (with a
  build from source), use the BLAS that SciPy ships. `ECA_HARMONY_KERNELS=blas`
  (or `avx2`) overrides it.
- **Initial centroids from e-means.** The clustering starts from
  [e-means](https://arxiv.org/abs/2611.09501) (mini-batch k-means with
  moving-average centroids) on a sample of 500 cells per cluster. Two passes
  end 1.1-1.3% below the loss of Lloyd's k-means stopped at its tolerance, in
  half the time on the CPU and the same time on the GPU. The batch is four
  times the paper's batch law: on a sample this small a step has a fixed
  cost. Harmony itself needs the same number of iterations either way.
- **The labels are not sorted.** Turning string batch labels into codes by
  sorting them (`np.unique`) takes 0.2 s for the object strings of 400,000
  cells, more than the rest of the CPU run and several times the GPU run. A
  hash table does it in 2-18 ms, and a pandas Categorical's codes are used as
  they are.
- **GPU**: the whole pipeline (ordering, k-means, clustering, correction) runs
  on the GPU and the matrix products use cuBLAS and the tensor cores. The
  block order is laid out so that every 128 rows hold cells of one batch,
  which turns the per-batch products of the correction into one batched call
  for all the batches of a block. In half precision a single kernel turns a
  block's PCs into its soft assignments: each warp takes 16 cells at a time,
  multiplies them with the centroids on the tensor cores, does the softmax on
  the products where they are, in registers, writes the result out once and
  adds it up per cluster. Before, cuBLAS wrote the products out as half
  precision and a softmax kernel read them back. On a block of hypomap's size
  (38,000 cells, 50 PCs, 100 clusters) the kernel takes 29 us instead of 62
  for the two, a whole hypomap run
  takes 14% less time, and as the products are no longer rounded to half
  precision before the softmax, the soft assignments are 6 times closer to a
  double-precision computation. In float32, with more than 128 clusters or
  PCs, or on compute capability 7.0, the product and the softmax stay separate
  kernels.

## Things to know

- **Repeatability.** The CPU version gives identical results for a given seed
  and thread count, and slightly different ones for another thread count. Two
  GPU runs with the same seed differ by about 2e-5 to 5e-5 (half) or 1e-7
  (float32).
- **One batch variable only.** To correct for several variables at once use
  rapids-singlecell or the original Harmony.
- **Results differ in the last digits between machines with AVX-512, with
  AVX2 only, and with neither** (about 1e-5 relative in float32): same
  arithmetic, another order. The kernels were only run on one Intel CPU
  (i9-10900X); the AVX2 figures come from that CPU with the build and
  OpenBLAS restricted to Haswell instructions, not from an AVX2-only machine.
- **The correction is fitted one pass early.** The ridge regression uses the
  soft assignments of the pass before the last and is applied to those of the
  last pass (which is why an iteration needs at least two passes), and
  convergence is tested one pass before the end of an iteration. Against
  fitting and applying on the same pass (measured on the CPU version), the
  embedding differs by 0.05-1.9%, where another seed changes it by 0.5-4.7%;
  the integration metrics agree within their seed-to-seed spread, and the
  number of iterations is the same on most runs (one more or one fewer on
  some).
- **Not bit-identical to brisc.** The difference is about that of another seed
  (the random numbers, the initialisation and the order of the updates
  differ).
- **GPU.** The library keeps global state: one call at a time, one GPU at a
  time. Buffers are kept between calls; `free_gpu_memory()` releases them.
  `device=` selects another card, but only device 0 has been tested.
- `eca_harmony.gpu.pca_gpu` is a chunked GPU PCA; treat it as experimental.

## Tests

```bash
pip install pytest harmonypy
pytest tests
```

The GPU tests are skipped when the GPU library is not built or there is no
GPU.

## Acknowledgements and licence

- The k-means and the Harmony implementation used internally as the reference
  come from [brisc](https://github.com/briscverse/brisc) (MIT licence,
  © Michael Wainberg and Keon Arbabi). The upstream commit is recorded in
  `UPSTREAM_COMMIT`; synced through 2026-12-02.
- The algorithm is [Harmony](https://github.com/immunogenomics/harmony) by
  Korsunsky et al., in its Harmony2 form.
- MIT licence, see `LICENSE`.
