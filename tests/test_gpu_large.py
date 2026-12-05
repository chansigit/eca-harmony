"""
Large-input tests of the GPU version, for GPUs with tens of GB or more (written for an H200, 141 GB).
Opt in with ECA_HARMONY_LARGE_TESTS=1: they fill most of the device memory. The sizes follow the free
device memory (and host memory for the host-input test); a test that does not fit is skipped.

The data are made on the GPU: 8 well separated cell types in 50 dimensions, 64 batches that each shift
all their cells by the same random offset, noise. Every test checks, on sampled rows:
  - all values are finite, and every row was corrected (none left as it was);
  - within each cell type the batch means move together: their spread falls by more than half;
  - the cell types stay apart (nearest-neighbour type purity);
also on the rows around the positions where 32-bit indices would overflow (byte offsets of rows of 50
floats, element indices, rows of 100 clusters, one thread per element or 32 per row).
"""
import os

import numpy as np
import pytest

if not os.environ.get('ECA_HARMONY_LARGE_TESTS'):
    pytest.skip('large-input tests: set ECA_HARMONY_LARGE_TESTS=1', allow_module_level=True)
cp = pytest.importorskip('cupy')
try:
    import eca_harmony.gpu as egpu
    egpu.eharmonize_gpu(np.random.default_rng(0).normal(size=(200, 5)).astype(np.float32), np.arange(200) % 2)
except (OSError, RuntimeError) as e:
    pytest.skip(f'GPU not usable: {e}', allow_module_level=True)

D, NTYPES, NBATCH = 50, 8, 64
# the implementation's cell limit (0.2.x: 2**31 / 32, about 67M cells)
LIMIT = getattr(egpu, 'MAX_CELLS', 2**31 // 32)
# device memory per cell, in place (input included), half precision: 64M cells took 21.8 GB in 0.2.x
IN_PLACE_BYTES = 360
# rows past which some 32-bit quantity would overflow
BOUNDARIES = sorted({2**31 // (4 * D), 2**31 // (2 * 100), 2**31 // 100, 2**31 // D, 2**31 // 32,
                     2**32 // (4 * D), 2**31, 2**32 // D})


def free_device_bytes():
    free, total = cp.cuda.Device().mem_info
    return free


def make(n, seed=0, chunk=1 << 22):
    """n cells on the GPU (float32, n x D) and their batches and cell types (int32, on the host)."""
    rs = cp.random.RandomState(seed)
    centers = rs.normal(0, 6, (NTYPES, D)).astype(cp.float32)
    offsets = rs.normal(0, 2, (NBATCH, D)).astype(cp.float32)
    X = cp.empty((n, D), cp.float32)
    t = cp.empty(n, cp.int32); b = cp.empty(n, cp.int32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        t[s:e] = rs.randint(0, NTYPES, e - s); b[s:e] = rs.randint(0, NBATCH, e - s)
        X[s:e] = centers[t[s:e]] + offsets[b[s:e]] + rs.standard_normal((e - s, D), dtype=cp.float32)
    cp.cuda.Device().synchronize()
    b, t = cp.asnumpy(b), cp.asnumpy(t)
    cp.get_default_memory_pool().free_all_blocks()   # (the library allocates outside CuPy's pool)
    return X, b, t


def sample_rows(n, size=60000):
    """Random rows plus windows around the overflow positions below n and the last rows; and which of the
    rows are the random ones."""
    rng = np.random.default_rng(1)
    rand = rng.choice(n, min(size, n), replace=False)
    rows = [rand] + [np.arange(max(0, p - 2048), min(n, p + 2048)) for p in BOUNDARIES + [n] if p <= n]
    rows = np.unique(np.concatenate(rows))
    return rows, np.isin(rows, rand)


def spread(Xs, b, t):
    """Mean over cell types and dimensions of the standard deviation of the batch means."""
    out = []
    for c in range(NTYPES):
        m = np.stack([Xs[(t == c) & (b == k)].mean(0) for k in range(NBATCH) if ((t == c) & (b == k)).sum() > 20])
        out.append(m.std(0).mean())
    return float(np.mean(out))


def type_purity(Xs, t, k=15, size=5000):
    i = np.random.default_rng(2).choice(len(Xs), min(size, len(Xs)), replace=False)
    Z, tt = Xs[i].astype(np.float64), t[i]
    sq = (Z ** 2).sum(1)
    d = sq[:, None] - 2 * Z @ Z.T + sq[None]
    np.fill_diagonal(d, np.inf)
    nn = np.argpartition(d, k, 1)[:, :k]
    return float((tt[nn] == tt[:, None]).mean())


def check(before, after, b, t, rows, rand):
    """`before` / `after`: the sampled rows (host) before and after the correction; `rand`: which of them
    are the random ones."""
    tr, br = t[rows], b[rows]
    assert np.isfinite(after).all()
    changed = np.abs(after - before).max(1) > 1e-4
    assert changed.all(), f'{(~changed).sum()} sampled rows left unchanged, e.g. row {rows[~changed][:5]}'
    # on the random rows: the batches of a cell type move together, the types stay apart
    s0, s1 = spread(before[rand], br[rand], tr[rand]), spread(after[rand], br[rand], tr[rand])
    assert s1 < 0.5 * s0, (s0, s1)
    assert type_purity(after[rand], tr[rand]) > 0.95
    # every sampled row ends up next to its own type's centre, as close as the random rows do: a row left
    # out, written to the wrong place or corrected with another batch's or cluster's terms would not
    cent = np.stack([after[rand & (tr == c)].mean(0) for c in range(NTYPES)])
    dist = np.sqrt(((after[:, None, :] - cent[None]) ** 2).sum(-1))
    wrong = dist.argmin(1) != tr
    assert wrong.mean() < 0.001, f'{wrong.sum()} sampled rows nearest another type, e.g. row {rows[wrong][:5]}'
    own = dist[np.arange(len(rows)), tr]
    typical = np.median(own[rand])
    for p in BOUNDARIES + [rows[-1] + 1]:
        w = (rows >= p - 2048) & (rows < p + 2048)
        if w.sum() > 1000:
            assert np.median(own[w]) < 1.2 * typical, (p, np.median(own[w]), typical)


def run_in_place(n, **kw):
    X, b, t = make(n)
    rows, rand = sample_rows(n)
    rows_g = cp.asarray(rows)
    before = cp.asnumpy(X[rows_g])
    Z = egpu.eharmonize_gpu(X, b, out=X, **kw)
    assert Z is X
    after = cp.asnumpy(X[rows_g])
    del X, Z, rows_g
    cp.get_default_memory_pool().free_all_blocks()
    egpu.free_gpu_memory()
    check(before, after, b, t, rows, rand)


def fit_in_place(fraction=0.85):
    return int(free_device_bytes() * fraction / IN_PLACE_BYTES)


def test_largest_in_place_below_the_cell_limit():
    n = min(LIMIT - 1, fit_in_place())
    if n < 20_000_000:
        pytest.skip(f'needs room for 20M cells ({n:,} fit)')
    run_in_place(n)


def test_above_the_cell_limit():
    # 0.2.x refuses more than LIMIT cells; with the limit lifted this checks the result
    n = max(LIMIT + 1_000_000, 100_000_000)
    if fit_in_place() < n:
        pytest.skip(f'needs room for {n:,} cells')
    try:
        run_in_place(n)
    except ValueError as e:
        if 'too many cells' in str(e):
            pytest.xfail(f'cell limit of this version ({LIMIT:,}): {e}')
        raise


@pytest.mark.parametrize('precision', ['half', 'float32'])
def test_both_precisions_at_scale(precision):
    # float32 takes about twice the working memory of half precision
    n = min(LIMIT - 1, 40_000_000, fit_in_place() // (2 if precision == 'float32' else 1))
    if n < 10_000_000:
        pytest.skip(f'needs room for 10M cells ({n:,} fit)')
    run_in_place(n, precision=precision)


def test_host_input_and_output_at_scale():
    # NumPy in and out: staged through pinned host memory (as much as the input)
    try:
        host_free = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (ValueError, OSError):
        pytest.skip('cannot tell the free host memory')
    n = min(LIMIT - 1, 40_000_000, fit_in_place(), int(host_free * 0.6 / (3 * 4 * D)))
    if n < 10_000_000:
        pytest.skip(f'needs room for 10M cells ({n:,} fit)')
    Xg, b, t = make(n)
    rows, rand = sample_rows(n)
    X = cp.asnumpy(Xg)
    del Xg
    cp.get_default_memory_pool().free_all_blocks()
    before = X[rows].copy()
    Z = egpu.eharmonize_gpu(X, b)
    assert isinstance(Z, np.ndarray) and Z.shape == X.shape
    after = Z[rows]
    del X, Z
    egpu.free_gpu_memory()
    check(before, after, b, t, rows, rand)
