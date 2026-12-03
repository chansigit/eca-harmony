# eca-harmony

为 ECA 项目定制的快速 Harmony 算法，借鉴了 brisc 等其他项目。

Fast [Harmony](https://github.com/immunogenomics/harmony) batch correction
(the Harmony2 model) on a matrix of principal components, in three
implementations:

- `brisc_harmony.harmonize`: the Harmony code of
  [brisc](https://github.com/briscverse/brisc) (MIT license, © Michael Wainberg
  and Keon Arbabi) as a standalone function. The upstream commit is recorded
  in `UPSTREAM_COMMIT`.
- `brisc_harmony.harmonize_fast`: a second CPU implementation with a
  sequential memory layout.
- `gpu/harmony_gpu.py`: a CUDA implementation taking NumPy, CuPy or PyTorch
  arrays.

The Python package is still called `brisc_harmony`.

## Results at a glance

All numbers are for the Harmony step alone, on 50 precomputed PCs with 100
clusters and every method's default settings (`theta=2`, `sigma=0.1`, ridge
penalty `lambda = 0.2 * E[batch, cluster]` as in Harmony2, convergence at a
1% change of the objective, at most 10 iterations). Every run converged, in 3
to 5 iterations, except where noted. Machine: i9-10900X (10 cores), RTX 3090
(24 GB). Time is the best of the calls after the first one in a process, one
process per run, never two at once.

Five real datasets (PCs, batch and cell-type labels from the datasets
themselves):

| dataset | cells | batches | harmonypy 2.1.0 | `harmonize` (brisc) | `harmonize_fast` | GPU | rapids-singlecell 0.18.1 |
|---|---|---|---|---|---|---|---|
| dkd | 39k | 11 | 0.81 s | 173 ms | 43 ms | 5.9 ms | 94 ms |
| gtex_v9 | 208k | 15 | 2.03 s | 554 ms | 192 ms | 19.6 ms | 263 ms |
| hypomap | 384k | 24 | 3.06 s | 560 ms | 214 ms | 20.5 ms | 412 ms |
| immune_cell_atlas | 325k | 12 | 2.53 s | 513 ms | 217 ms | 22.0 ms | 352 ms |
| mouse_pancreas_atlas | 291k | 56 | 3.93 s (not converged) | 503 ms | 168 ms | 19.8 ms | 342 ms |

Peak memory beyond the input array, same runs (host memory for the CPU
methods, GPU memory for the GPU methods, which take and return CuPy arrays):

| dataset | input | `harmonize` (brisc) | `harmonize_fast` | GPU | rapids-singlecell |
|---|---|---|---|---|---|
| dkd | 7 MiB | 47 MiB | 55 MiB | 72 MiB | 68 MiB |
| gtex_v9 | 40 MiB | 184 MiB | 176 MiB | 286 MiB | 298 MiB |
| hypomap | 73 MiB | 311 MiB | 298 MiB | 516 MiB | 684 MiB |
| immune_cell_atlas | 62 MiB | 269 MiB | 255 MiB | 438 MiB | 460 MiB |
| mouse_pancreas_atlas | 55 MiB | 245 MiB | 241 MiB | 400 MiB | 388 MiB |

Integration quality is the same for all of them within seed-to-seed noise
(batch mixing, cell-type purity and macro-averaged purity of the 30 nearest
neighbours on 30,000 sampled cells; hypomap, for example: 0.113 / 0.982 /
0.830). The exception is harmonypy on mouse_pancreas_atlas, which stopped at
10 iterations with a lower purity (0.970 against 0.979). harmonypy was run
once per dataset; its memory was not measured.

Larger inputs are synthetic: the hypomap PCs resampled with noise and extra
batch shifts, 480 batches. They show speed and memory, not integration
quality on a real atlas of that size.

| cells | `harmonize` (brisc) | `harmonize_fast` | GPU | rapids-singlecell |
|---|---|---|---|---|
| 1M | 2.40 s | 0.57 s | 0.09 s | 0.77 s |
| 10M | 22.8 s | 4.6 s | 0.62 s | 3.27 s |
| 16M | | | | 5.41 s |
| 24M | | | 1.9 s | |
| 32M | | | 2.5 s | |
| 40M | | | 2.9 s | |

GPU memory of the library itself is about 340 bytes per cell (plus a fixed
1.2 GB of scratch above 2M cells); 40M cells corrected in place use 24.4 of
the card's 24.6 GB. The 24M-40M figures are first calls, including
allocation; rapids-singlecell was not tried beyond 16M. The first GPU call in
a process takes about 0.24 s more (CUDA start-up).

`harmonize_fast` and the GPU version store their two working arrays in half
precision by default, where the hardware supports it; see below for what
that changes (the result moves by 0.02-0.2%, against 1.3-5.9% between two
seeds).

Synced with upstream through 6e43e6a (2026-12-02): the soft assignments are
computed relative to each cell's largest exponent, so that a row can no longer
underflow to all zeros (NaN output) when `sigma` is small, here in all three
implementations; `kmeans.pyx` is upstream's current file (k-means|| fixes for
duplicate cells and large inputs); negative seeds are accepted.

`harmonize` is a multithreaded Cython/OpenMP implementation of Harmony2, with
a k-means initialization. It takes a NumPy PC matrix and batch labels. It does
not need brisc's `SingleCell`, polars, h5py or any other brisc dependency.

## Install

```bash
pip install .                    # or: python setup.py build_ext --inplace
BRISC_HARMONY_MARCH= pip install .   # portable build, not tuned to this CPU
```

Requires a C++17 compiler with OpenMP, plus `numpy`, `scipy` and `Cython>=3`.
On macOS, install `libomp` and set `OMP_PREFIX` if it isn't in `/opt/homebrew/opt/libomp`.

## Usage

```python
from brisc_harmony import harmonize
Z = harmonize(pcs, batch_labels)          # (n_cells, n_pcs) float32
adata.obsm['X_harmony'] = harmonize(adata.obsm['X_pca'], adata.obs['batch'])
```

Its parameters and defaults match `brisc.SingleCell.harmonize()`: `theta=2`,
`sigma=0.1`, `alpha=0.2`, `max_iterations=10`, `max_clustering_iterations=4`,
`block_proportion=0.05`, `num_clusters=clip(n/30, 1, 100)`, and so on. See the docstring.

## Addition not in brisc

`harmonize(..., update_Y_per_block=True)` updates the centroids after every
block of cells instead of once per clustering iteration. It keeps `R.T @ Z`
exact by adding each chunk's `(R_new - R_old).T @ Z`, so it introduces no
approximation. It is off by default, and the default path matches brisc.

## Faster settings

Measured on five real atlases (39k to 384k cells, 11 to 56 batches), these
settings ran about 2x faster than the brisc defaults. Batch mixing and
cell-type purity stayed within seed-to-seed noise:

```python
Z = harmonize(pcs, batch_labels,
              update_Y_per_block=True, max_clustering_iterations=2,
              block_proportion=0.1,
              num_threads=<number of physical cores>)
```

The defaults are unchanged and match brisc.

## A faster CPU implementation (`harmonize_fast`)

```python
from brisc_harmony import harmonize_fast
Z = harmonize_fast(PCs, batch_labels)          # same arguments as harmonize_gpu
```

`harmonize()` is brisc's code. `harmonize_fast()` (`brisc_harmony/fast.pyx`)
is a second implementation of the same model with the data layout of the GPU
version: the cells are physically reordered once into random blocks, each
sorted by batch, so every pass reads memory in order instead of fetching one
random row per cell; a block's diversity penalty is computed once per block
rather than once per 256 cells for every batch; the soft assignments are only
stored on the last clustering pass of an iteration, and the sums the
correction needs are taken in that same pass; k-means runs on a sample of 500
cells per cluster. Defaults are the "faster settings" below.

i9-10900X (10 cores), best of several runs:

| dataset | cells | `harmonize` | `harmonize`, faster settings | `harmonize_fast` |
|---|---|---|---|---|
| dkd | 39k | 197 ms | 93 ms | 39 ms |
| gtex_v9 | 208k | 504 ms | 316 ms | 181 ms |
| hypomap | 384k | 510 ms | 344 ms | 194 ms |
| immune_cell_atlas | 325k | 460 ms | 308 ms | 207 ms |
| mouse_pancreas_atlas | 291k | 614 ms | 408 ms | 157 ms |
| synthetic, 480 batches | 1M | 2.40 s | 1.57 s | 0.57 s |
| synthetic, 480 batches | 10M | 22.8 s | 14.8 s | 4.55 s |

Batch mixing and cell-type purity are the same within seed noise. The
embedding differs from `harmonize()`'s by about as much as another seed's.
It needs one more copy of the PCs in memory than `harmonize()`, and its
results are repeatable for a given seed and thread count (not across thread
counts, unlike `harmonize()`). Per cell and pass, one thread now spends its
time almost entirely in the two matrix products and the `exp()`.

`precision='half'` (the default `'auto'` picks it where the CPU has F16C, i.e.
any x86-64 with AVX2) stores the normalised PCs and the soft assignments as
float16 and converts them a chunk at a time, in cache; the arithmetic, the
input and the output stay float32. Same speed as `'float32'` (within 3% on the
five datasets, 4.73 s against 4.78 s at 10M cells), 300 bytes per cell less
memory at 50 PCs and 100 clusters, and a result that differs by ~1e-4
relative.

One process per run on the real datasets, input excluded from the memory
figures (peak resident memory for the CPU runs; for the GPU runs, peak device
memory with CuPy arrays in and out):

| dataset | cells | `harmonize` | `harmonize_fast`, half | GPU, half | rapids-singlecell 0.18.1 |
|---|---|---|---|---|---|
| dkd | 39k | 173 ms, 47 MiB | 43 ms, 55 MiB | 5.9 ms, 72 MiB | 94 ms, 68 MiB |
| gtex_v9 | 208k | 554 ms, 184 MiB | 192 ms, 176 MiB | 19.6 ms, 286 MiB | 263 ms, 298 MiB |
| hypomap | 384k | 560 ms, 311 MiB | 214 ms, 298 MiB | 20.5 ms, 516 MiB | 412 ms, 684 MiB |
| immune_cell_atlas | 325k | 513 ms, 269 MiB | 217 ms, 255 MiB | 22.0 ms, 438 MiB | 352 ms, 460 MiB |
| mouse_pancreas_atlas | 291k | 503 ms, 245 MiB | 168 ms, 241 MiB | 19.8 ms, 400 MiB | 342 ms, 388 MiB |

Times are the best of the calls after the first; the first call of a process
takes about 0.24 s more on the GPU (CUDA start-up; 0.3-0.7 s for
rapids-singlecell). At this size the GPU version uses its faster mode with
600 bytes per cell of scratch.

Integer batch labels are now turned into codes by counting instead of sorting
(both functions): 10M labels took 2.5 s of `np.unique`, now 0.06 s.

## What was extracted

| file | origin |
|---|---|
| `brisc_harmony/harmonize.pyx` | `brisc/harmonize.pyx` without `label_transfer()` |
| `brisc_harmony/kmeans.pyx` | `brisc/kmeans.pyx`, unchanged (centroid initialization) |
| `brisc_harmony/cyutils.pxd` | `brisc/cyutils.pxd`, unchanged (NUMA allocators, BLAS and RNG helpers) |
| `brisc_harmony/cyutils.pyx` | `NumaBuffer` only, from `brisc/cyutils.pyx` |
| `brisc_harmony/threadpoolctl.py` | `brisc/threadpoolctl.py`, unchanged |
| `brisc_harmony/api.py` | the NumPy-level part of `SingleCell.harmonize()` from `brisc/single_cell.py` |

`setup.py` is a simpler version of brisc's. brisc builds x86-64-v2, v3 and v4
variants and picks one at runtime. This setup does a single build with
`-march=native`, so the compiled module is tuned to the machine that built it.

## GPU version (`gpu/`)

A separate CUDA C++ implementation of the same model (per-block centroid
updates, 2 clustering iterations, 10% blocks), with everything on the GPU:
k-means initialisation, clustering, ridge correction. It is not part of the
`brisc_harmony` package and only needs NumPy at run time (plus SciPy for
`pca_gpu`, and CuPy / PyTorch only if you pass or ask for their arrays).

```sh
CUDA_HOME=/usr/local/cuda-12.8 gpu/build.sh     # needs nvcc, cuBLAS, cuSOLVER
```

```python
import sys; sys.path.insert(0, 'gpu')
from harmony_gpu import harmonize_gpu, pca_gpu, warmup

warmup(background=True)                     # optional, see "Start-up cost"
Z = harmonize_gpu(pcs, batch_labels)        # NumPy in, NumPy out

# PCA and Harmony without leaving the GPU
pcs = pca_gpu(X_csr, 50, output='cupy')     # or output='torch'
Z = harmonize_gpu(pcs, batch_labels)        # CuPy in -> CuPy out
```

### Arrays on the GPU

`harmonize_gpu` accepts NumPy arrays, CuPy arrays and PyTorch tensors (CPU or
CUDA) and returns the same kind; `output='numpy' | 'cupy' | 'torch'` or a
preallocated `out=` (which may be the input, for in-place correction) override
that. CuPy arrays and CUDA tensors are read and written where they are, which
removes the host transfer: 41 -> 30 ms on hypomap, 8 -> 6 ms on dkd. Float64 or
non-contiguous inputs are converted to float32 first. Batch labels may be on
the GPU too (numeric); they are copied to the host, which is negligible. With a
GPU output the call returns as soon as the work is queued on CUDA's default
stream, like CuPy and PyTorch operations do.

### PCA (`pca_gpu`)

PCA of a sparse cells x genes matrix (typically log-normalised counts of the
highly variable genes) with every gene scaled to zero mean and unit variance,
as brisc's `pca()` and scanpy's `scale` + `pca` do. The method is exact
(covariance matrix + eigendecomposition) rather than iterative, and chunked
over cells: a chunk of cells is expanded to a dense scaled matrix on the GPU,
added to the genes x genes Gram matrix, and discarded; a second sweep projects
the cells. GPU memory is O(non-zeros + chunk x genes + genes^2).

| dataset | cells x genes | brisc `pca()` (16 threads) | `pca_gpu` |
|---|---|---|---|
| dkd | 39k x 2000 | 375 ms | 67 ms |
| gtex_v9 | 209k x 2000 | 1049 ms | 156 ms |
| hypomap | 385k x 2000 | 3337 ms | 240 ms |
| immune_cell_atlas | 330k x 2000 | 2715 ms | 177 ms |
| mouse_pancreas_atlas | 302k x 2000 | 2515 ms | 177 ms |

The scores agree with brisc's (IRLBA) to a per-PC correlation of 0.9997 or
better, and with a float64 reference to about 1e-4.

`max_value=10` clips the scaled values to [-10, 10] before the PCA, like
`scanpy.pp.scale(max_value=10)` and Seurat's `ScaleData`. brisc cannot do this
(it never forms the scaled matrix); here it costs nothing. The default is no
clipping, as in brisc. Clipping is not a small change: on the five datasets it
removes 15-42% of the total variance and moves the PCs by 17-30%. After Harmony
it improved cell-type purity on three datasets (by up to 0.02) and lowered it
on two (macro purity by up to 0.02), and batch mixing was slightly lower on
four of five, so there is no clear winner.

Limits: the CSR arrays are kept on the GPU (8 bytes per non-zero) and staged
through pinned host memory of the same size, so very large matrices need a
streaming variant that does not exist yet. Cost grows with genes^2 (Gram) and
genes^3 (eigendecomposition); it is meant for a few thousand genes.

### Start-up cost

The first call in a process pays for CUDA start-up (about 0.3 s) and the first
call on a larger dataset than before allocates buffers. `warmup()` does the
former up front; `warmup(num_cells, num_PCs, num_batches)` also allocates, and
`background=True` does it in a thread while you load data. First call on
hypomap: 311 ms without, 61 ms after `warmup()`, 42 ms (steady state) after
`warmup(num_cells, ...)`.

### Harmony timings

Measured on an RTX 3090 (PCIe 3), NumPy array in, NumPy array out, best of 9,
against official brisc 0.2.6 with 16 threads on an i9-10900X:

| dataset | cells | brisc | GPU |
|---|---|---|---|
| dkd | 39k | 151 ms | 8 ms |
| gtex_v9 | 208k | 504 ms | 30 ms |
| hypomap | 384k | 577 ms | 43 ms |
| immune_cell_atlas | 325k | 477 ms | 36 ms |
| mouse_pancreas_atlas | 291k | 677 ms | 35 ms |
| hypomap x3 + noise | 1.15M | 1872 ms | 114 ms |

Batch mixing and cell-type purity stay inside brisc's seed-to-seed range on
the five real datasets. The embedding itself differs from brisc's by about as
much as a different seed does (the random numbers and the k-means
initialisation are not the same).

#### Millions of cells, and rapids-singlecell

RTX 3090 (24 GB), arrays on the GPU in and out (CuPy), best of several runs.
The 1M-16M data are the hypomap PCs resampled with noise and extra batch
shifts (480 batches); they are not a real atlas of that size.
rapids-singlecell is 0.18.1, `harmonize()` with its defaults (Harmony2,
4 clustering iterations, 5% blocks); "same settings" runs this library with
`max_clustering_iterations=4, block_proportion=0.05`.

| dataset | cells | GPU (defaults) | GPU (same settings) | rapids-singlecell |
|---|---|---|---|---|
| dkd | 39k | 7 ms | 12 ms | 88 ms |
| gtex_v9 | 208k | 25 ms | 43 ms | 283 ms |
| hypomap | 384k | 26 ms | 42 ms | 404 ms |
| immune_cell_atlas | 325k | 28 ms | 38 ms | 347 ms |
| mouse_pancreas_atlas | 291k | 23 ms | 37 ms | 333 ms |
| synthetic | 1M | 0.11 s | 0.15 s | 0.77 s |
| synthetic | 5M | 0.38 s | 0.62 s | 1.84 s |
| synthetic | 10M | 0.78 s | 1.23 s | 3.27 s |
| synthetic | 16M | 1.39 s | 2.20 s | 5.41 s |

Batch mixing and cell-type purity agree between the three to within seed
noise. Timings on this card vary by about 10% from run to run (it clocks down
when warm). The table was measured with float32 storage, before the
half-precision option below existed.

#### Half-precision storage (`precision=`)

The two big working arrays, the normalised PCs and the cells x clusters soft
assignments, can be kept as float16. The matrix products then run on the
tensor cores (accumulating in float32); the input, the corrections and the
output stay float32. `precision='auto'` (the default) uses it where
`half_precision_supported()` says the GPU can (compute capability >= 7.0 and a
cuBLAS that accepts the products), else float32; `'half'` / `'float32'` force
one. bfloat16 was measured too: the same speed as float16 on this card, with
three bits less mantissa, so it is not used.

| 10M cells, arrays on the GPU | float32 | half |
|---|---|---|
| time, scratch for all cells | 0.80 s | 0.62 s |
| time, `correction_chunk=2**21` | 0.85 s | 0.68 s |
| library memory, `correction_chunk=2**21` | 758 B/cell | 458 B/cell |
| batch mixing / purity / macro purity | 0.4411 / 0.9807 / 0.8117 | 0.4411 / 0.9807 / 0.8117 |

On the five real datasets the three metrics are unchanged to the fourth
decimal (5 seeds each) and the embedding moves by 0.03-0.1%, against 1.4-6.7%
between two seeds. Largest runs on the 24 GB card (synthetic data, 480
batches, first call, including allocation):

| cells | float32 | half |
|---|---|---|
| 24M, corrected in place on the GPU | 2.3 s | 1.9 s |
| 32M, in place | out of memory | 2.5 s |
| 40M, in place | out of memory | 2.9 s (24.4 of 24.6 GB in use) |
| 24M, NumPy in and out | 3.9 s | 3.5 s |
| 32M, NumPy in and out | out of memory | 4.3 s |
| 40M, NumPy in and out | out of memory | 5.4 s |

Things to know:

- Buffers are kept between calls; `free_gpu_memory()` releases them. Only one
  call runs at a time (the library has global state), and one GPU at a time:
  `device=` selects it, switching devices frees the buffers. Other devices
  than 0 are untested.
- If CuPy or PyTorch wheels have already loaded their own CUDA libraries, the
  wrapper loads the rest of that same set before the library, so that cuBLAS
  and cuSOLVER do not come from two different CUDA releases.
- GPU memory at 50 PCs and 100 clusters: about 340 bytes per cell with
  half-precision storage, 640 with float32 (200 more with NumPy input), plus
  the caller's own arrays. When there is room for another 600 bytes per cell
  the correction step uses it and is 10-15% faster; otherwise it works in
  chunks of 2**21 cells (`correction_chunk=` forces a chunk size).
- With half-precision storage two runs with the same seed differ by ~2e-5
  relative (float32: ~1e-7).
- After the first Harmony iteration the soft cluster assignments are carried
  over to the next one (as in the original Harmony) instead of being
  recomputed from the centroids (as in brisc). Same metrics, one pass over
  the cells x clusters matrix less per iteration.
- Large NumPy result arrays are allocated without transparent huge pages:
  with them, the first write could stall for tens of seconds while the
  kernel compacted memory.
- k-means runs on a random sample of 500 cells per cluster by default
  (`kmeans_sample=0` uses all cells).
- `tau` (discounting `theta` for small batches) works as in the CPU version;
  `early_stopping` and the non-per-block centroid update are not
  implemented. Results are repeatable only to ~1e-4 between runs (floating
  point atomics).
- With NumPy input and output about a third of the time is the PCIe transfer
  of the PCs and the result (none with GPU arrays). `half_transfer=True` sends
  both as float16, which saves a few percent but is not exact.
