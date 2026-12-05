# Benchmarks for a new GPU

What the README's GPU figures and the comparison with rapids-singlecell come from, packaged to run on
another GPU (written for an H200: 141 GB, compute capability 9.0). One script runs everything, one step
at a time; run it on a GPU no one else is using, since times and memory are measured.

| file | what |
|---|---|
| `run_h200.sh` | the whole check: tests, comparison, capacity, profile, summary |
| `bench_gpu.py` | eca vs rapids-singlecell on one dataset, one process: time, GPU memory, metrics |
| `capacity.py` | how many cells eca corrects in place on the GPU |
| `../tests/test_gpu_large.py` | correctness at large sizes (opt-in: `ECA_HARMONY_LARGE_TESTS=1`) |
| `export_data.py` | the five real datasets from their .h5ad files to `.npz` (run where the files are) |
| `make_synthetic.py` | synthetic data for 1M+ cells (the README's, any size) |
| `summarize.py` | the results as Markdown tables (`summary.md`) |

## Setup

1. **Data.** Copy the directory of the five `<dataset>.npz` (made by `export_data.py`, about 240 MB) to the
   machine and point `ECA_BENCH_DATA` at it. The synthetic data is made there on the first run
   (`SYN_MILLIONS`, default 100: 20 GB of disk).

2. **eca-harmony.** Any Python 3.10-3.14:

   ```bash
   python -m venv eca && . eca/bin/activate
   pip install https://github.com/chansigit/eca-harmony/releases/download/v0.2.3/eca_harmony-0.2.3-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl  # your Python's
   pip install nvidia-cublas-cu12 nvidia-cusolver-cu12 cupy-cuda12x pytest
   ```

   The wheel has machine code for compute capability 9.0. To test the repository's code instead, build it
   (`pip install .` and `eca_harmony/gpu/build.sh`) and use that environment.

3. **rapids-singlecell** (optional; needs Python 3.13 or later):

   ```bash
   python3.13 -m venv rsc && . rsc/bin/activate
   pip install "rapids-singlecell-cu12[rapids]==0.19.0rc2"
   ```

   (The source package `rapids-singlecell` does not build at the moment: its wheel packaging adds a
   module twice. The `-cu12` wheel has machine code up to compute capability 9.0.) Its first call
   compiles kernels for about 12 s, once; the timings leave the first call out.

## Run

```bash
cd somewhere/for/results
PY=$HOME/eca/bin/python RSC_PY=$HOME/rsc/bin/python ECA_BENCH_DATA=$HOME/benchdata \
  QUICK=1 bash /path/to/eca-harmony/benchmarks/run_h200.sh       # 2-3 minutes: checks the setup
PY=... RSC_PY=... ECA_BENCH_DATA=... bash /path/to/eca-harmony/benchmarks/run_h200.sh   # about 1-2 hours
```

The results go to `./results-<host>-<date>/` (or `OUT`): `summary.md`, the JSON lines behind it
(`bench.jsonl`, `capacity.jsonl`), the test logs and, if `nsys` is installed, a profile of eca on hypomap
and on 10M cells (`prof_*`: kernel and API summaries as CSV; the `.nsys-rep` files are optional to send).

## What it measures

- **Tests:** the full test suite, then `test_gpu_large.py`: in place up to the cell limit or the memory,
  half and float32 at 40M cells, NumPy input at 40M, and 100M+ cells (expected to fail with eca-harmony
  0.2.x, whose limit is 2**31 / 32, about 67M cells; it passes once the limit is lifted).
- **Comparison** (`bench.jsonl`): eca with its defaults (`ours`) and with rapids-singlecell's clustering
  settings (`ours_matched`), rapids-singlecell with its defaults (`rsc`) and with `bfloat16=True`
  (`rsc_bf16`); the five real datasets and 1M to 100M synthetic cells; two rounds, the second in reverse
  order. Input already on the GPU, result left there; time = best of the calls after the first; memory =
  peak device memory above the input; metrics on 30,000 sampled cells over the first three seeds.
- **Capacity** (`capacity.jsonl`): eca in place at 24M, 64M, 100M, 200M and 400M cells (as far as
  `SYN_MILLIONS` goes): first and later calls, peak memory with the input, metrics before and after.
  Above the cell limit the line records the refusal.
- **Profile:** where the time goes on one GPU of this kind (kernel launches, host synchronisation or the
  kernels themselves), to decide what to tune.
