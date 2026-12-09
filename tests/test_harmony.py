import os

import numpy as np
import pytest

from eca_harmony._brisc import harmonize          # brisc's implementation (reference)


def make_data(seed=0, n_per=1500, n_pcs=20):
    """Three cell types x three batches; each batch has its own offset."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 5, (3, n_pcs))
    offsets = rng.normal(0, 3, (3, n_pcs))
    PCs, batch, celltype = [], [], []
    for b in range(3):
        for c in range(3):
            n = n_per // 3
            PCs.append(centers[c] + offsets[b] + rng.normal(0, 1, (n, n_pcs)))
            batch += [f'batch{b}'] * n
            celltype += [c] * n
    return (np.vstack(PCs).astype(np.float32), np.array(batch),
            np.array(celltype))


def subprocess_env(**extra):
    """
    The environment for a Python subprocess that must import this same
    eca_harmony: its directory first on PYTHONPATH, followed by the caller's
    own PYTHONPATH (which may be where numpy is found, as in a container that
    keeps its packages outside site-packages). No empty entry, which would put
    the working directory on the path.
    """
    import eca_harmony
    here = os.path.dirname(os.path.dirname(eca_harmony.__file__))
    path = os.pathsep.join(p for p in (here, os.environ.get('PYTHONPATH')) if p)
    return dict(os.environ, PYTHONPATH=path, **extra)


def knn_purity(X, labels, k=15):
    d = ((X[:, None] - X[None]) ** 2).sum(-1)
    nn = np.argsort(d, 1)[:, 1:k + 1]
    return (labels[nn] == labels[:, None]).mean()


def test_corrects_batches_and_keeps_biology():
    PCs, batch, celltype = make_data()
    Z = harmonize(PCs, batch, num_threads=4)
    assert Z.shape == PCs.shape and Z.dtype == np.float32
    assert np.isfinite(Z).all()
    # 3 batches -> chance purity ~1/3; before correction it's ~1
    assert knn_purity(PCs, batch) > 0.95
    assert knn_purity(Z, batch) < 0.85
    assert knn_purity(Z, celltype) > 0.95


def test_deterministic_across_thread_counts():
    PCs, batch, _ = make_data(seed=1)
    a = harmonize(PCs, batch, num_threads=1, seed=3)
    b = harmonize(PCs, batch, num_threads=1, seed=3)
    c = harmonize(PCs, batch, num_threads=8, seed=3)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a, c, atol=1e-3)


def test_matches_harmonypy():
    harmonypy = pytest.importorskip('harmonypy')
    import pandas as pd
    PCs, batch, celltype = make_data(seed=2)
    Z = harmonize(PCs, batch, num_threads=4)
    ho = harmonypy.run_harmony(PCs.astype(np.float64),
                               pd.DataFrame({'b': batch}), ['b'],
                               random_state=0, verbose=False)
    Zr = np.asarray(ho.Z_corr)
    Zr = Zr.T if Zr.shape[0] != PCs.shape[0] else Zr
    # Same quality of mixing/conservation as the reference implementation
    assert abs(knn_purity(Z, batch) - knn_purity(Zr, batch)) < 0.1
    assert knn_purity(Zr, celltype) > 0.95
    # Per-PC agreement between the two corrected embeddings
    corr = [np.corrcoef(Z[:, j], Zr[:, j])[0, 1] for j in range(Z.shape[1])]
    assert np.median(corr) > 0.999, corr


def test_input_validation():
    PCs, batch, _ = make_data(n_per=300)
    with pytest.raises(ValueError):
        harmonize(PCs, batch[:-1])
    with pytest.raises(ValueError):
        harmonize(PCs, batch, chunk_size_Harmony=17)
    with pytest.raises(ValueError):
        harmonize(PCs, batch, alpha=1.0)


def test_update_Y_per_block_is_exact():
    # With a single block and a single Harmony iteration, updating Y after
    # every block is mathematically the same as updating it once per
    # clustering iteration, so only floating-point rounding may differ.
    PCs, batch, _ = make_data(seed=4)
    kw = dict(block_proportion=1.0, max_iterations=1, num_threads=4)
    for mci in (1, 3):
        a = harmonize(PCs, batch, max_clustering_iterations=mci, **kw)
        b = harmonize(PCs, batch, max_clustering_iterations=mci,
                      update_Y_per_block=True, **kw)
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)


def test_update_Y_per_block_quality():
    PCs, batch, celltype = make_data(seed=5)
    a = harmonize(PCs, batch, num_threads=4)
    b = harmonize(PCs, batch, num_threads=4, update_Y_per_block=True,
                  max_clustering_iterations=2)
    assert np.isfinite(b).all()
    assert abs(knn_purity(a, batch) - knn_purity(b, batch)) < 0.02
    assert knn_purity(b, celltype) > 0.95


# ---- harmonize_fast: the second CPU implementation (block-ordered layout)

def test_fast_corrects_batches_and_keeps_biology():
    from eca_harmony import eharmonize as harmonize_fast
    PCs, batch, celltype = make_data()
    Z, info = harmonize_fast(PCs, batch, num_threads=4, return_info=True)
    assert Z.shape == PCs.shape and Z.dtype == np.float32 and np.isfinite(Z).all()
    assert 1 <= info['iterations'] <= 10 and info['converged']
    assert knn_purity(Z, batch) < 0.85
    assert knn_purity(Z, celltype) > 0.95


def test_fast_matches_harmonize():
    from eca_harmony import eharmonize as harmonize_fast
    PCs, batch, celltype = make_data(seed=2)
    ref = harmonize(PCs, batch, update_Y_per_block=True, max_clustering_iterations=2,
                    block_proportion=0.1, num_threads=4)
    Z = harmonize_fast(PCs, batch, num_threads=4)
    corr = [np.corrcoef(ref[:, j], Z[:, j])[0, 1] for j in range(PCs.shape[1])]
    assert np.median(corr) > 0.99
    assert abs(knn_purity(ref, batch) - knn_purity(Z, batch)) < 0.05
    assert abs(knn_purity(ref, celltype) - knn_purity(Z, celltype)) < 0.02


def test_fast_repeatable_and_label_dtype_independent():
    from eca_harmony import eharmonize as harmonize_fast
    PCs, batch, _ = make_data(seed=1)
    a = harmonize_fast(PCs, batch, seed=3, num_threads=4)
    assert np.array_equal(a, harmonize_fast(PCs, batch, seed=3, num_threads=4))
    codes = np.unique(batch, return_inverse=True)[1]
    assert np.array_equal(a, harmonize_fast(PCs, codes, seed=3, num_threads=4))
    assert np.array_equal(a, harmonize_fast(PCs, codes * 7 - 20, seed=3, num_threads=4))
    assert not np.array_equal(a, harmonize_fast(PCs, batch, seed=4, num_threads=4))
    # another thread count: the same bits
    assert np.array_equal(a, harmonize_fast(PCs, batch, seed=3, num_threads=3))


def test_fast_many_batches_odd_sizes_and_options():
    from eca_harmony import eharmonize as harmonize_fast
    rng = np.random.default_rng(0)
    n = 5003
    celltype = rng.integers(0, 4, n)
    batch = rng.integers(0, 37, n)
    batch[:3] = 37                                    # a batch of three cells
    PCs = (rng.normal(0, 4, (4, 12))[celltype] + rng.normal(0, 1.5, (38, 12))[batch] +
           rng.normal(0, 1, (n, 12))).astype(np.float32)
    for kw in (dict(), dict(block_proportion=1.0), dict(block_proportion=0.013),
               dict(kmeans_sample=0), dict(tau=5), dict(num_clusters=7),
               dict(max_iterations=1), dict(num_threads=1), dict(num_threads=7)):
        kw.setdefault('num_threads', 4)
        Z = harmonize_fast(PCs, batch, **kw)
        assert np.isfinite(Z).all()
        assert knn_purity(Z, celltype) > 0.9, kw
        assert knn_purity(Z, batch) < knn_purity(PCs, batch), kw


def test_fast_input_validation():
    from eca_harmony import eharmonize as harmonize_fast
    PCs, batch, _ = make_data()
    bad = PCs.copy(); bad[5] = np.nan
    with pytest.raises(ValueError):
        harmonize_fast(bad, batch)
    # one bad entry, either working precision, float64 read in place
    for v in (np.nan, np.inf, -np.inf):
        for dtype in (np.float32, np.float64):
            for precision in ('auto', 'float32'):
                one = PCs.astype(dtype); one[9, 3] = v
                with pytest.raises(ValueError):
                    harmonize_fast(one, batch, precision=precision)
    zero = PCs.copy(); zero[7] = 0
    with pytest.raises(ValueError):
        harmonize_fast(zero, batch)
    with pytest.raises(ValueError):
        harmonize_fast(PCs, batch[:-1])
    with pytest.raises(ValueError):
        harmonize_fast(PCs, batch, alpha=1.5)
    with pytest.raises(ValueError):
        harmonize_fast(PCs, batch, num_clusters=len(PCs))


def test_factorize_matches_unique():
    from eca_harmony.api import _factorize
    rng = np.random.default_rng(0)
    words = np.array(['b', 'a', 'c', 'batch10', 'batch9', ''])
    for labels in (rng.integers(-5, 40, 1000), rng.integers(0, 10**12, 1000),
                   rng.integers(0, 3, 1000).astype(np.uint8),
                   rng.integers(0, 2, 1000).astype(bool),
                   rng.integers(3, 9, 1000).astype(np.int32),             # not from 0
                   rng.integers(0, 50, 1000).astype(np.uint32) * 2,       # gaps
                   rng.integers(0, 4, 1000).astype(np.uint64),
                   words[rng.integers(0, 6, 1000)],                   # <U7
                   words[rng.integers(0, 6, 1000)].astype('S'),       # bytes
                   words[rng.integers(0, 6, 1000)].astype(object),    # Python strings
                   np.sort(words[rng.integers(0, 6, 1000)]),          # in runs
                   np.array([f'sample{i % 700}' for i in range(5000)]),  # many labels: the table grows
                   np.array([f'sample{i % 700}' for i in range(5000)], dtype=object),
                   np.array([3, 'x', 3.0, 'y', 'x'], dtype=object)[[0, 2, 0, 2, 2]],
                   rng.normal(size=50).round(1)):
        uniq, inv = np.unique(labels, return_inverse=True)
        codes, n = _factorize(labels)
        assert n == len(uniq) and np.array_equal(codes, inv.ravel()), labels.dtype
        assert codes.dtype == np.int32 and codes.flags.c_contiguous
        assert _factorize(labels[::-1])[1] == n and _factorize(list(labels))[1] == n
    assert _factorize(np.array([], dtype='U3')) [1] == 0
    for bad in (np.array(['a', None, 'b'], dtype=object), np.array(['a', np.nan], dtype=object)):
        with pytest.raises(ValueError):
            _factorize(bad)
    with pytest.raises(ValueError):
        _factorize(np.zeros((3, 2), int))


def test_factorize_uses_int32_codes_as_they_are():
    # labels that already are the codes 0..B-1 (int32, contiguous) are not copied
    from eca_harmony.api import _factorize
    labels = np.random.default_rng(0).integers(0, 7, 10_000).astype(np.int32)
    codes, n = _factorize(labels)
    assert n == 7 and np.shares_memory(codes, labels)


def test_factorize_categorical():
    pd = pytest.importorskip('pandas')
    from eca_harmony.api import _factorize
    from eca_harmony import eharmonize
    rng = np.random.default_rng(1)
    raw = np.array(['t3', 't1', 'unused', 't2', 't10'])[rng.choice([0, 1, 3, 4], 2000)]
    uniq, inv = np.unique(raw, return_inverse=True)
    # categories in an order of their own, one of them unused
    cat = pd.Categorical(raw, categories=['t3', 'unused', 't10', 't1', 't2'])
    for labels in (cat, pd.Series(cat), pd.Series(raw), pd.Series(raw).astype('category')):
        codes, n = _factorize(labels)
        assert n == len(uniq) and np.array_equal(codes, inv)
    with pytest.raises(ValueError):
        _factorize(pd.Categorical(['a', None, 'b']))
    # and the embedding does not depend on how the labels are passed
    PCs, batch, _ = make_data()
    ref = eharmonize(PCs, batch, num_threads=2)
    for labels in (pd.Series(batch), pd.Categorical(batch), list(batch), batch.astype(object)):
        assert np.array_equal(eharmonize(PCs, labels, num_threads=2), ref)


def _far_from_centroids(seed=0):
    # eight cell types in orthogonal directions but only three clusters: most
    # cells are far from every centroid, which with a small sigma used to
    # underflow every exp() of a row and give NaN
    rng = np.random.default_rng(seed)
    n = 3000
    celltype, batch = rng.integers(0, 8, n), rng.integers(0, 3, n)
    PCs = (np.eye(8, 20, dtype=np.float32)[celltype] * 10 +
           rng.normal(0, 1.0, (3, 20))[batch] + rng.normal(0, 0.5, (n, 20)))
    return PCs.astype(np.float32), batch


def test_small_sigma_does_not_underflow():
    from eca_harmony import eharmonize as harmonize_fast
    PCs, batch = _far_from_centroids()
    kw = dict(sigma=0.005, num_clusters=3, num_threads=4)
    assert np.isfinite(harmonize(PCs, batch, **kw)).all()
    assert np.isfinite(harmonize(PCs, batch, update_Y_per_block=True, **kw)).all()
    assert np.isfinite(harmonize_fast(PCs, batch, **kw)).all()


def test_negative_seed_and_kmeans_barbar_duplicates():
    from eca_harmony import eharmonize as harmonize_fast
    PCs, batch, celltype = make_data()
    for f in (harmonize, harmonize_fast):
        Z = f(PCs, batch, seed=-7, num_threads=4)
        assert np.isfinite(Z).all() and knn_purity(Z, celltype) > 0.95
    # k-means|| on data with many exact duplicates (fixed upstream 2026-12)
    dup = np.repeat(PCs[:300], 10, axis=0)
    Z = harmonize(dup, np.tile(batch[:300], 10), kmeans_barbar=True, num_clusters=20,
                  num_threads=4)
    assert np.isfinite(Z).all()
    with pytest.raises(ValueError):       # fewer distinct cells than clusters
        harmonize(np.repeat(PCs[:5], 60, axis=0), np.arange(300) % 2, kmeans_barbar=True,
                  num_clusters=10, num_threads=4)


def test_fast_half_precision():
    from eca_harmony import eharmonize as harmonize_fast
    from eca_harmony.fast import half_supported
    PCs, batch, celltype = make_data(seed=5)
    with pytest.raises(ValueError):
        harmonize_fast(PCs, batch, precision='double')
    if not half_supported():
        with pytest.raises(ValueError):
            harmonize_fast(PCs, batch, precision='half')
        return
    for kw in (dict(), dict(kmeans_sample=0), dict(block_proportion=0.013), dict(num_threads=1),
               dict(tau=5), dict(sigma=0.005, num_clusters=3)):
        kw = {'num_threads': 4, **kw}
        ref = harmonize_fast(PCs, batch, **kw)
        Z, info = harmonize_fast(PCs, batch, precision='half', return_info=True, **kw)
        assert info['precision'] == 'half' and np.isfinite(Z).all()
        assert np.linalg.norm(Z - ref) / np.linalg.norm(ref) < 5e-3, kw
    assert harmonize_fast(PCs, batch, precision='auto', return_info=True,
                          num_threads=4)[1]['precision'] == 'half'
    assert knn_purity(Z, celltype) > 0.9


@pytest.mark.parametrize('kernels', ['auto', 'avx2'])
@pytest.mark.parametrize('n_pcs,num_clusters,precision', [
    (20, None, 'float32'), (50, 100, 'float32'), (7, 37, 'float32'),
    (70, 130, 'float32'), (33, 16, 'float32'), (50, 100, 'half'),
    (21, 43, 'half')])
def test_kernels_match_blas(kernels, n_pcs, num_clusters, precision, monkeypatch):
    # the hand-written kernels (gemm_kernels.h: three matrix products and the
    # softmax) against the BLAS and the compiled loop they replace: the same
    # arithmetic in another order. Odd shapes exercise the tails, the
    # single-row tiles and the column blocks
    import eca_harmony.fast as fast
    from eca_harmony import eharmonize
    monkeypatch.delenv('ECA_HARMONY_KERNELS', raising=False)
    monkeypatch.setattr(fast, 'kernels', kernels)
    level = fast.kernel_level()
    if level == 0 or (kernels == 'auto' and level == 1):   # nothing (new) to test
        pytest.skip('no such kernels on this machine')
    if precision == 'half' and not fast.half_supported():
        pytest.skip('no float16 support in this build')
    assert level == (1 if kernels == 'avx2' else 2)
    PCs, batch, _ = make_data(n_per=3000, n_pcs=n_pcs)
    out = {}
    for k in kernels, 'blas':
        monkeypatch.setattr(fast, 'kernels', k)
        out[k] = eharmonize(PCs, batch, num_clusters=num_clusters,
                            precision=precision, num_threads=4)
    assert np.isfinite(out[kernels]).all()
    tolerance = 2e-3 if precision == 'float32' else 2e-2
    assert np.abs(out[kernels] - out['blas']).max() < tolerance * np.abs(out['blas']).max()


def test_kernels_switches(monkeypatch):
    import eca_harmony.fast as fast
    monkeypatch.setenv('ECA_HARMONY_KERNELS', 'blas')
    assert fast.kernel_level() == 0
    monkeypatch.setenv('ECA_HARMONY_KERNELS', 'avx2')
    assert fast.kernel_level() <= 1
    monkeypatch.setenv('ECA_HARMONY_KERNELS', 'nonsense')
    with pytest.raises(ValueError):
        fast.kernel_level()


def _many_batches(seed=0, n=6000, num_batches=60, n_pcs=20):
    # batches of very different sizes, some of a handful of cells: with several
    # threads, many batches per chunk and batches shared between threads
    rng = np.random.default_rng(seed)
    sizes = rng.dirichlet(np.full(num_batches, 0.3))
    batch = rng.choice(num_batches, n, p=sizes)
    batch[:num_batches] = np.arange(num_batches)       # every batch occurs
    celltype = rng.integers(0, 4, n)
    PCs = (rng.normal(0, 5, (4, n_pcs))[celltype] + rng.normal(0, 2, (num_batches, n_pcs))[batch] +
           rng.normal(0, 1, (n, n_pcs))).astype(np.float32)
    return PCs, batch, celltype


@pytest.mark.parametrize('precision', ['float32', 'half'])
def test_thread_counts_agree(precision):
    # the sums are taken per group of chunks, not per thread: every number of
    # threads gives the same bits, with either k-means
    import eca_harmony.fast as fast
    from eca_harmony import eharmonize
    if precision == 'half' and not fast.half_supported():
        pytest.skip('no float16 support in this build')
    PCs, batch, celltype = _many_batches()
    ref = eharmonize(PCs, batch, num_threads=1, precision=precision)
    assert knn_purity(ref, celltype) > 0.9
    scale = np.abs(ref).max()
    for num_threads in (2, 3, 7, 16):
        Z = eharmonize(PCs, batch, num_threads=num_threads, precision=precision)
        assert np.array_equal(Z, ref), (num_threads, np.abs(Z - ref).max() / scale)
    ref = eharmonize(PCs, batch, num_threads=1, precision=precision, kmeans_epochs=0)
    for num_threads in (3, 16):
        assert np.array_equal(eharmonize(PCs, batch, num_threads=num_threads, precision=precision,
                                         kmeans_epochs=0), ref), num_threads


def test_out_and_in_place():
    from eca_harmony import eharmonize
    PCs, batch, _ = make_data()
    for precision in ('float32', 'auto'):
        ref = eharmonize(PCs, batch, num_threads=3, precision=precision)
        buf = np.empty_like(PCs)
        assert eharmonize(PCs, batch, num_threads=3, precision=precision, out=buf) is buf
        assert np.array_equal(buf, ref)
        work = PCs.copy()
        assert eharmonize(work, batch, num_threads=3, precision=precision, out=work) is work
        assert np.array_equal(work, ref)
    for bad in (np.empty(PCs.shape, np.float64), np.empty((len(PCs), 3), np.float32),
                np.empty_like(PCs)[:, ::-1], PCs.tolist()):
        with pytest.raises(ValueError):
            eharmonize(PCs, batch, out=bad)
    with pytest.raises(ValueError):   # overlapping, but not the same rows
        big = np.zeros((len(PCs) + 1, PCs.shape[1]), np.float32)
        big[:-1] = PCs
        eharmonize(big[:-1], batch, out=big[1:])
    with pytest.raises(ValueError):   # cannot correct a float64 array in place
        PCs64 = PCs.astype(np.float64)
        eharmonize(PCs64, batch, out=PCs64)


def test_first_pass_on_a_few_blocks(monkeypatch):
    # the first, penalty-free pass visits only some of the blocks when they are
    # big enough: the integration must be as good as when it visits all
    import eca_harmony.api as api
    from eca_harmony import eharmonize
    PCs, batch, celltype = make_data(n_per=30000)
    result, mixing = {}, {}
    for cells_per_cluster in (10, 10**9):
        monkeypatch.setattr(api, '_FIRST_PASS_CELLS_PER_CLUSTER', cells_per_cluster)
        Z, info = eharmonize(PCs, batch, num_threads=4, num_clusters=20, return_info=True)
        idx = np.random.default_rng(0).choice(len(Z), 3000, replace=False)
        result[cells_per_cluster] = Z
        mixing[cells_per_cluster] = knn_purity(Z[idx], batch[idx])
        assert knn_purity(Z[idx], celltype[idx]) > 0.95
        assert mixing[cells_per_cluster] < 0.85
    assert abs(mixing[10] - mixing[10**9]) < 0.02
    assert not np.array_equal(result[10], result[10**9])
    assert np.abs(result[10] - result[10**9]).mean() < 0.05 * np.abs(result[10]).mean()


def test_needs_two_clustering_passes():
    from eca_harmony import eharmonize
    PCs, batch, _ = make_data()
    with pytest.raises(ValueError):
        eharmonize(PCs, batch, max_clustering_iterations=1)
    Z = eharmonize(PCs, batch, max_clustering_iterations=3, num_threads=2)
    assert np.isfinite(Z).all()


def test_input_layouts_and_types():
    # float64 and row-sliced inputs are read where they are, other layouts are
    # converted first: the result is that of the float32 C-contiguous array
    import eca_harmony.fast as fast
    from eca_harmony import eharmonize
    PCs, batch, _ = make_data()
    for precision in ('float32', 'auto'):
        ref = eharmonize(PCs, batch, num_threads=3, precision=precision)
        wide = np.zeros((2 * len(PCs), PCs.shape[1] + 3), np.float64)
        wide[::2, :PCs.shape[1]] = PCs
        for other in (PCs.astype(np.float64), np.asfortranarray(PCs), wide[::2, :PCs.shape[1]],
                      PCs[::-1][::-1], PCs.astype(np.float64).tolist(), PCs.astype('>f4')):
            Z = eharmonize(other, batch, num_threads=3, precision=precision)
            assert Z.dtype == np.float32 and np.array_equal(Z, ref)
    assert fast.rows_readable(PCs.astype(np.float64)) and fast.rows_readable(wide[::2, :5])
    assert not fast.rows_readable(np.asfortranarray(PCs)) and not fast.rows_readable(PCs[:, ::2])
    assert not fast.rows_readable(PCs.astype(np.int32)) and not fast.rows_readable(PCs.tolist())
    bad = PCs.astype(np.float64); bad[3, 2] = np.inf
    with pytest.raises(ValueError):
        eharmonize(bad, batch)
    big = PCs.astype(np.float64); big[3] *= 1e30      # finite as float64, not as float32
    with pytest.raises(ValueError):
        eharmonize(big, batch)


def test_emeans_and_lloyd_initialisation():
    # e-means (the default initialisation) against Lloyd's algorithm on the
    # same sample: a loss at least as low as Lloyd's stopped at its tolerance
    import eca_harmony.fast as fast
    from eca_harmony import eharmonize
    rng = np.random.default_rng(3)
    centers = rng.normal(size=(40, 20))
    X = centers[rng.integers(0, 40, 20000)] + 0.7 * rng.normal(size=(20000, 20))
    X = np.ascontiguousarray(X / np.linalg.norm(X, axis=1, keepdims=True), dtype=np.float32)

    def loss(Y):
        return float(((X ** 2).sum(1)[:, None] - 2 * X @ Y.T + (Y ** 2).sum(1)[None]).min(1).sum())
    for K in (40, 7, 130):
        lloyd, em, em2 = (np.empty((K, 20), np.float32) for _ in range(3))
        assert 1 <= fast.kmeans(X, lloyd, 25, 1e-2, 5, 4) <= 25
        batch = fast.emeans(X, em, 2, 5, 4)
        assert batch & (batch - 1) == 0 and 1 <= batch <= len(X) // 2
        fast.emeans(X, em2, 2, 5, 4)
        assert np.array_equal(em, em2) and np.isfinite(em).all()
        assert loss(em) < 1.02 * loss(lloyd)
    for epochs in (0.5, 1, 3.5):          # part passes, more passes; tiny inputs
        fast.emeans(X[:300], em[:5], epochs, 1, 3)
        assert np.isfinite(em[:5]).all()
    PCs, batch, celltype = make_data()
    for epochs in (0, 2, 4):              # 0: Lloyd's algorithm
        Z = eharmonize(PCs, batch, kmeans_epochs=epochs, num_threads=3)
        assert knn_purity(Z, celltype) > 0.95 and knn_purity(Z, batch) < 0.85
    with pytest.raises(ValueError):
        eharmonize(PCs, batch, kmeans_epochs=-1)


@pytest.mark.parametrize('name,value', [
    ('sigma', np.nan), ('sigma', np.inf), ('sigma', 1e-100), ('theta', np.nan),
    ('theta', 1e39), ('tau', np.nan), ('alpha', np.nan), ('alpha', 0.9999999999),
    ('tolerance', np.nan), ('kmeans_tolerance', np.nan), ('block_proportion', np.nan),
    ('kmeans_epochs', np.nan), ('max_iterations', 2**32), ('num_clusters', 2**32),
    ('kmeans_sample', -1)])
def test_fast_refuses_bad_parameters(name, value):
    # NaN passed the old range checks, and values that only fail as float32
    # (1e-100 -> 0, 1e39 -> inf, 0.9999999999 -> 1) or as a C int (2**32 -> 0)
    # left the output unwritten or invalid
    from eca_harmony import eharmonize
    PCs, batch, _ = make_data(n_per=300)
    with pytest.raises(ValueError):
        eharmonize(PCs, batch, **{name: value})


def test_fast_infinite_tolerance():
    from eca_harmony import eharmonize
    PCs, batch, _ = make_data(n_per=300)
    Z, info = eharmonize(PCs, batch, tolerance=np.inf, kmeans_epochs=0,
                         kmeans_tolerance=np.inf, return_info=True)
    # (Lloyd's algorithm compares two losses: it stops after its second iteration)
    assert info['iterations'] == 1 and info['kmeans_iterations'] == 2
    assert np.isfinite(Z).all()


def test_fast_values_too_large_for_half():
    from eca_harmony import eharmonize, fast
    if not fast.half_supported():
        pytest.skip('no F16C')
    PCs, batch, _ = make_data(n_per=300)
    big = PCs * np.float32(1e4)                # up to ~1e5: float16 overflows
    Z, info = eharmonize(big, batch, return_info=True)
    assert info['precision'] == 'float32' and np.isfinite(Z).all()
    assert np.array_equal(Z, eharmonize(big, batch, precision='float32'))
    with pytest.raises(ValueError):
        eharmonize(big, batch, precision='half')
    below = PCs * np.float32(16000 / np.abs(PCs).max())
    Z, info = eharmonize(below, batch, return_info=True)
    assert info['precision'] == 'half' and np.isfinite(Z).all()


def test_fast_zero_centroid():
    # one cluster whose cells cancel out: its centroid has no direction
    from eca_harmony import eharmonize
    X = np.array([[-1.], [1.]], np.float32)
    for precision in ('float32', 'auto'):
        out = np.full_like(X, 1234)
        Z = eharmonize(X, np.zeros(2, int), max_iterations=1, num_threads=1,
                       precision=precision, out=out)
        assert np.array_equal(Z, X)            # one batch: nothing to correct


def test_fast_out_overlapping_with_another_row_step():
    from eca_harmony import eharmonize
    base = np.random.default_rng(0).normal(size=(120, 5)).astype(np.float32)
    with pytest.raises(ValueError):            # the same start, other rows
        eharmonize(base[::2], np.arange(60) % 3, out=base[:60])


def test_factorize_integer_extremes():
    from eca_harmony._labels import factorize
    for dtype in (np.int8, np.uint8, np.int16, np.int32, np.int64, np.uint64):
        lo, hi = np.iinfo(dtype).min, np.iinfo(dtype).max
        codes, n = factorize(np.array([hi, lo, hi], dtype))
        assert n == 2 and codes.tolist() == [1, 0, 1], dtype
        codes, n = factorize(np.array([hi, hi - 2, hi - 1], dtype))   # dense path
        assert n == 3 and codes.tolist() == [2, 0, 1], dtype


def test_import_keeps_cpu_affinity():
    import subprocess, sys
    if not hasattr(os, 'sched_setaffinity'):
        pytest.skip('Linux only')
    cpu = min(os.sched_getaffinity(0))
    code = (f'import os; os.sched_setaffinity(0, {{{cpu}}}); import eca_harmony; '
            f'print(sorted(os.sched_getaffinity(0)))')
    out = subprocess.run([sys.executable, '-c', code], env=subprocess_env(), capture_output=True,
                         text=True, check=True).stdout
    assert out.strip() == f'[{cpu}]'


def test_blas_limits_restored_after_overlapping_calls():
    from eca_harmony import api
    from eca_harmony.threadpoolctl import _loaded_libraries
    blas = [lib for lib in _loaded_libraries() if lib.user_api == 'blas']
    if not blas:
        pytest.skip('no BLAS library found')
    before = [lib.get() for lib in blas]
    first, second = api._single_threaded_blas(4), api._single_threaded_blas(4)
    first.__enter__(); second.__enter__()
    first.__exit__(None, None, None)           # the first call ends first
    assert all(lib.get() == 1 for lib in blas)  # the second still runs limited
    second.__exit__(None, None, None)
    assert [lib.get() for lib in blas] == before


def test_reference_under_an_openmp_thread_limit():
    # the k-means of brisc_harmonize splits the cells among the threads it asks
    # for: with fewer it crashed
    import subprocess, sys
    code = ('import numpy as np; from eca_harmony.api import brisc_harmonize; '
            'rng = np.random.default_rng(0); X = rng.normal(size=(5000, 10)); '
            'Z = brisc_harmonize(X, np.arange(5000) % 4, num_threads=4); '
            'print(bool(np.isfinite(Z).all()))')
    run = subprocess.run([sys.executable, '-c', code], env=subprocess_env(OMP_THREAD_LIMIT='1'),
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and run.stdout.strip() == 'True', run.stderr[-500:]


def test_factorize_incomparable_labels_and_numpy_nan():
    from eca_harmony.api import _factorize
    # labels that do not compare (1 and 'A'): in order of first appearance, as
    # for a Categorical of them (sorting them raised TypeError)
    codes, n = _factorize(np.array([1, 'A', 1, 'A', 2.5], dtype=object))
    assert n == 3 and codes.tolist() == [0, 1, 0, 1, 2]
    # NumPy's float32 is no Python float, but its NaN is a missing value all the
    # same (each one became a batch of its own)
    with pytest.raises(ValueError, match='missing'):
        _factorize(np.array(['a', np.float32('nan'), 'b', np.float32('nan')], dtype=object))


def test_info_counts_a_partial_kmeans_pass():
    from eca_harmony import eharmonize
    PCs, batch, _ = make_data(n_per=300)
    _, info = eharmonize(PCs, batch, kmeans_epochs=0.5, return_info=True)
    assert info['kmeans_iterations'] == 1   # was int(0.5) = 0; the GPU reports passes begun


def test_threads_pinned_for_the_call_only():
    # one thread per CPU of this thread's set: pinned (thread 0 on the first
    # CPU), the set back after it; with fewer threads nothing is pinned
    from eca_harmony import eharmonize, fast
    cpus = os.sched_getaffinity(0)
    if len(cpus) < 2:
        pytest.skip('needs two CPUs')
    handle = fast.pin_threads(len(cpus))
    try:
        assert handle and os.sched_getaffinity(0) == {min(cpus)}
    finally:
        fast.unpin_threads(len(cpus), handle)
    assert os.sched_getaffinity(0) == cpus
    assert fast.pin_threads(len(cpus) - 1) == 0
    PCs, batch, _ = make_data(n_per=300)
    eharmonize(PCs, batch, num_threads=len(cpus))
    assert os.sched_getaffinity(0) == cpus


def test_all_cpus_by_default_under_omp_proc_bind():
    # libgomp binds the loading thread to one CPU under OMP_PROC_BIND; the
    # default thread count comes from the mask, which was then 1
    import subprocess, sys
    code = ('import os; n = len(os.sched_getaffinity(0)); import eca_harmony; '
            'print(len(os.sched_getaffinity(0)) == n)')
    run = subprocess.run([sys.executable, '-c', code], env=subprocess_env(OMP_PROC_BIND='close'),
                         capture_output=True, text=True, timeout=300)
    assert run.returncode == 0 and run.stdout.strip() == 'True', run.stderr[-500:]


def test_verbose_error_stops_the_run(monkeypatch):
    # an exception where the objective is printed (a KeyboardInterrupt, a
    # closed pipe) stops the iterations and is raised by the call
    import sys
    from eca_harmony import eharmonize

    class Broken:
        def write(self, text):
            if 'objective' in text:
                raise RuntimeError('stop here')

        def flush(self):
            pass

    PCs, batch, _ = make_data()
    monkeypatch.setattr(sys, 'stdout', Broken())
    with pytest.raises(RuntimeError, match='stop here'):
        eharmonize(PCs, batch, num_threads=2, verbose=True)
