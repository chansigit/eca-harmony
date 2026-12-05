#!/bin/bash
# The whole check on a new GPU (written for an H200), one step at a time: tests, the comparison with
# rapids-singlecell, how many cells fit, a profile. See README.md here.
#
#   PY=/path/to/env/bin/python RSC_PY=/path/to/rsc-env/bin/python ECA_BENCH_DATA=/path/to/benchdata \
#     bash run_h200.sh
#
# PY       Python with eca-harmony, CuPy and pytest (required)
# RSC_PY   Python with rapids-singlecell-cu12 0.19 (optional: without it, eca only)
# ECA_BENCH_DATA  the five <dataset>.npz from export_data.py; synthetic data is made there (default ../benchdata)
# SYN_MILLIONS    millions of synthetic cells to make (default 100: 20 GB on disk)
# OUT      results directory (default ./results-<host>-<date>)
# QUICK=1  a short run to check the setup: dkd and 1M cells, one round, no large tests or profile
set -u
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE")
PY=${PY:?set PY to the Python with eca-harmony and CuPy}
RSC_PY=${RSC_PY:-}
export ECA_BENCH_DATA=${ECA_BENCH_DATA:-$REPO/benchdata}
SYN=${SYN_MILLIONS:-100}
QUICK=${QUICK:-0}
OUT=${OUT:-$PWD/results-$(hostname -s)-$(date +%Y%m%d-%H%M)}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
log() { echo "### $(date +%H:%M:%S) $*" | tee -a "$OUT/progress.log"; }
cd "$OUT"   # (not the repository root: there `import eca_harmony` would find the unbuilt sources)

for f in dkd gtex_v9 hypomap immune_cell_atlas mouse_pancreas_atlas; do
  [ -f "$ECA_BENCH_DATA/$f.npz" ] || { echo "missing $ECA_BENCH_DATA/$f.npz (export_data.py)"; exit 1; }
done
"$PY" -c "import eca_harmony.gpu, cupy" || { echo "PY cannot import eca_harmony.gpu and cupy"; exit 1; }

log environment
nvidia-smi > env-nvidia-smi.txt 2>&1
"$PY" -c "import sys, json; sys.path.insert(0, '$HERE'); from common import device_info; print(json.dumps(device_info(), indent=1))" > env.json
[ -n "$RSC_PY" ] && "$RSC_PY" -c "import rapids_singlecell as r; print(r.__version__)" > env-rsc.txt 2>&1
cat env.json

log "test suite"
"$PY" -m pytest -q -p no:cacheprovider "$REPO/tests" > tests.log 2>&1; tail -1 tests.log
if [ "$QUICK" != 1 ]; then
  log "large-input tests"
  ECA_HARMONY_LARGE_TESTS=1 "$PY" -m pytest -v -rs -p no:cacheprovider --durations=0 "$REPO/tests/test_gpu_large.py" \
    > tests_large.log 2>&1; tail -1 tests_large.log
fi

need=$([ "$QUICK" = 1 ] && echo 1 || echo "$SYN")
have=$("$PY" -c "import numpy as np; print(len(np.load('$ECA_BENCH_DATA/synthetic.npy', mmap_mode='r')))" 2>/dev/null || echo 0)
if [ "$have" -lt "$(( ${need%.*} * 1000000 ))" ]; then
  log "synthetic data: $need M cells"
  "$PY" "$HERE/make_synthetic.py" --cells "$need" > synthetic.log 2>&1 || { tail synthetic.log; exit 1; }
fi

bench() {  # method dataset reps
  local py=$PY; case $1 in rsc*) py=$RSC_PY; [ -n "$py" ] || return;; esac
  timeout 5400 "$py" "$HERE/bench_gpu.py" "$@" 2>>bench.err | grep '^{' >> bench.jsonl \
    || echo "{\"method\": \"$1\", \"dataset\": \"$2\", \"error\": \"failed (bench.err)\"}" >> bench.jsonl
}
if [ "$QUICK" = 1 ]; then
  sets="dkd:3 syn1:3"; rounds=1
else
  sets="dkd:9 gtex_v9:9 hypomap:9 immune_cell_atlas:9 mouse_pancreas_atlas:9 syn1:5 syn10:3 syn24:3 syn50:2"
  [ "${SYN%.*}" -ge 100 ] && sets="$sets syn100:2"
  rounds=2
fi
for round in $(seq $rounds); do
  methods="ours ours_matched rsc rsc_bf16"; [ "$round" = 2 ] && methods="rsc_bf16 rsc ours_matched ours"
  for s in $sets; do
    log "round $round: ${s%:*}"
    for m in $methods; do bench "$m" "${s%:*}" "${s#*:}"; done
  done
done

if [ "$QUICK" != 1 ]; then
  for n in 24 64 100 200 400; do
    [ "$n" -le "${SYN%.*}" ] || continue
    log "capacity: $n M cells in place"
    timeout 5400 "$PY" "$HERE/capacity.py" "$n" 2 2>>capacity.err | grep '^{' >> capacity.jsonl
  done
  if command -v nsys > /dev/null; then
    for s in hypomap:5 syn10:3; do
      log "profile: ${s%:*}"
      nsys profile -t cuda,osrt -f true -o "prof_${s%:*}" "$PY" "$HERE/bench_gpu.py" ours "${s%:*}" "${s#*:}" > "prof_${s%:*}.log" 2>&1
      nsys stats -f csv -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum -o "prof_${s%:*}" "prof_${s%:*}.nsys-rep" >> "prof_${s%:*}.log" 2>&1
    done
  else
    log "nsys not found: no profile"
  fi
fi

log summary
"$PY" "$HERE/summarize.py" "$OUT" > /dev/null
log "done: $OUT (send this directory; the .nsys-rep files are optional)"
