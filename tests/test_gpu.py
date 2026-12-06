"""Tests for the GPU implementation (gpu/). Skipped without the built library or a GPU."""
import os
import sys

import numpy as np
import pytest

import eca_harmony
if not os.path.exists(os.path.join(os.path.dirname(eca_harmony.__file__), 'gpu', 'libharmony_gpu.so')):
    pytest.skip('eca_harmony/gpu/libharmony_gpu.so not built', allow_module_level=True)
try:
    from eca_harmony.gpu import eharmonize_gpu as harmonize_gpu
    harmonize_gpu(np.random.default_rng(0).normal(size=(200, 5)).astype(np.float32),
                  np.arange(200) % 2)
except (OSError, RuntimeError) as e:
    pytest.skip(f'GPU not usable: {e}', allow_module_level=True)

from eca_harmony._brisc import harmonize          # brisc's implementation (reference)
from test_harmony import make_data, knn_purity, subprocess_env


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def test_gpu_corrects_batches_and_keeps_biology():
    PCs, batch, celltype = make_data()
    Z = harmonize_gpu(PCs, batch)
    assert Z.shape == PCs.shape and Z.dtype == np.float32 and np.isfinite(Z).all()
    assert knn_purity(Z, batch) < 0.85
    assert knn_purity(Z, celltype) > 0.95


def test_gpu_matches_cpu():
    PCs, batch, celltype = make_data(seed=2)
    cpu = harmonize(PCs, batch, update_Y_per_block=True, max_clustering_iterations=2,
                    block_proportion=0.1, num_threads=4)
    gpu = harmonize_gpu(PCs, batch)
    corr = [np.corrcoef(cpu[:, j], gpu[:, j])[0, 1] for j in range(PCs.shape[1])]
    assert np.median(corr) > 0.99
    assert abs(knn_purity(cpu, batch) - knn_purity(gpu, batch)) < 0.05
    assert abs(knn_purity(cpu, celltype) - knn_purity(gpu, celltype)) < 0.02


def test_gpu_repeatable_and_label_dtype_independent():
    PCs, batch, _ = make_data(seed=1)
    a = harmonize_gpu(PCs, batch, seed=3)
    b = harmonize_gpu(PCs, batch, seed=3)
    codes = np.unique(batch, return_inverse=True)[1]
    c = harmonize_gpu(PCs, codes, seed=3)           # dense int codes
    e = harmonize_gpu(PCs, codes * 7 + 2, seed=3)   # int codes with gaps
    # float atomics make the summation order vary slightly between runs
    assert rel(a, b) < 1e-3 and rel(c, a) < 1e-3 and rel(e, a) < 1e-3


def test_gpu_half_transfer_close_to_exact():
    PCs, batch, _ = make_data(seed=4)
    exact = harmonize_gpu(PCs, batch)
    half, info = harmonize_gpu(PCs, batch, half_transfer=True, return_info=True)
    assert rel(half, exact) < 5e-3
    assert info['iterations'] >= 1 and info['kmeans_iterations'] >= 1


def test_gpu_out_and_in_place():
    PCs, batch, _ = make_data(seed=5)
    ref = harmonize_gpu(PCs, batch)
    out = np.empty_like(PCs)
    assert harmonize_gpu(PCs, batch, out=out) is out and rel(out, ref) < 1e-3
    for half in (False, True):
        buf = PCs.copy()
        harmonize_gpu(buf, batch, out=buf, half_transfer=half)
        assert rel(buf, ref) < 5e-3


def test_gpu_many_batches_and_odd_sizes():
    rng = np.random.default_rng(0)
    PCs = rng.normal(size=(4321, 33)).astype(np.float32)
    batch = rng.integers(0, 150, 4321)
    Z = harmonize_gpu(PCs, batch, num_clusters=137, block_proportion=0.07)
    assert np.isfinite(Z).all() and Z.shape == PCs.shape


def test_gpu_cluster_counts():
    # The soft assignments take one of several paths. In half precision on
    # compute capability 7.5 and later, with K and the number of PCs up to 128,
    # one kernel takes the products as well (its rows of PCs copied by word for
    # an even number up to 64, by word in a loop above that, by half for an odd
    # number). Otherwise the product comes first, then the softmax kernel: K a
    # multiple of 4 up to 128 (vector loads), any other K up to 128, K above
    # 128. All of them give the CPU version's result.
    from eca_harmony import eharmonize
    from eca_harmony.gpu import half_precision_supported
    for d, Ks in ((20, (36, 37, 137)), (31, (36,)), (70, (37,))):
        PCs, batch, _ = make_data(seed=8, n_pcs=d)
        for K in Ks:
            cpu = eharmonize(PCs, batch, num_clusters=K, num_threads=4)
            for precision in ['float32'] + (['half'] if half_precision_supported() else []):
                assert rel(harmonize_gpu(PCs, batch, num_clusters=K, precision=precision), cpu) < 1e-3


def test_gpu_input_validation():
    PCs, batch, _ = make_data()
    bad = PCs.copy(); bad[5, 3] = np.nan
    with pytest.raises(ValueError):
        harmonize_gpu(bad, batch)
    with pytest.raises(ValueError):
        harmonize_gpu(PCs, batch[:-1])
    with pytest.raises(ValueError):
        harmonize_gpu(PCs, batch, alpha=1.5)
    with pytest.raises(ValueError):
        harmonize_gpu(PCs, batch, out=np.empty((3, 3), np.float32))


# ---- PCA

def make_counts(n=3000, g=300, seed=0):
    sp = pytest.importorskip('scipy.sparse')
    rs = np.random.default_rng(seed)
    X = rs.poisson(rs.gamma(0.3, 2.0, size=(1, g)) * rs.gamma(2.0, 0.5, size=(n, 1))).astype(np.float32)
    X[0, 0] = 60  # one extreme value, so clipping matters
    X[:, 5] = 0   # a constant gene
    return sp.csr_matrix(np.log1p(X))


def exact_pca(X, k, max_value=None):
    D = X.toarray().astype(np.float64)
    sd = D.std(0, ddof=1)
    sd[sd == 0] = 1
    Z = (D - D.mean(0)) / sd
    if max_value:
        Z = np.clip(Z, -max_value, max_value)
    Z -= Z.mean(0)
    w, v = np.linalg.eigh(Z.T @ Z / (len(Z) - 1))
    return Z @ v[:, ::-1][:, :k], w[::-1][:k]


@pytest.mark.parametrize('max_value', [None, 10.0])
def test_pca_matches_exact(max_value):
    from eca_harmony.gpu import pca_gpu
    X = make_counts()
    ref, w = exact_pca(X, 10, max_value)
    P, info = pca_gpu(X, 10, max_value=max_value, return_info=True)
    assert P.shape == (X.shape[0], 10) and P.dtype == np.float32
    np.testing.assert_allclose(info['explained_variance'], w, rtol=1e-3)
    for j in range(10):
        assert abs(np.corrcoef(P[:, j], ref[:, j])[0, 1]) > 0.999
    assert info['components'].shape == (10, X.shape[1])
    assert (np.abs(info['components']).max(1) == info['components'].max(1)).all()  # sign convention
    assert 0 < info['explained_variance_ratio'].sum() < 1


def test_pca_clipping_changes_result_and_chunks_do_not():
    from eca_harmony.gpu import pca_gpu
    X = make_counts()
    P = pca_gpu(X, 10)
    assert rel(pca_gpu(X, 10, chunk_size=700), P) < 1e-2
    assert rel(pca_gpu(X, 10, max_value=10), P) > 1e-2


def test_pca_input_formats():
    from eca_harmony.gpu import pca_gpu
    X = make_counts(n=1500)
    P = pca_gpu(X, 8)
    assert rel(pca_gpu(X.tocsc(), 8), P) < 1e-5
    assert rel(pca_gpu(X.toarray(), 8), P) < 1e-5
    U = X.copy()
    for r in range(200):  # unsorted column indices
        a, b = U.indptr[r], U.indptr[r + 1]
        U.indices[a:b] = U.indices[a:b][::-1].copy()
        U.data[a:b] = U.data[a:b][::-1].copy()
    assert rel(pca_gpu(U, 8), P) < 1e-5
    with pytest.raises(ValueError):
        pca_gpu(X, 0)
    bad = X.copy()
    bad.data[3] = np.nan
    with pytest.raises(ValueError):
        pca_gpu(bad, 8)


# ---- arrays that already live on the GPU

def test_cupy_input_output():
    cp = pytest.importorskip('cupy')
    from eca_harmony.gpu import pca_gpu
    PCs, batch, _ = make_data()
    ref = harmonize_gpu(PCs, batch)
    codes = np.unique(batch, return_inverse=True)[1]  # device label arrays must be numeric
    Z = harmonize_gpu(cp.asarray(PCs), cp.asarray(codes))
    assert isinstance(Z, cp.ndarray) and Z.dtype == cp.float32
    assert rel(cp.asnumpy(Z), ref) < 1e-3
    assert rel(harmonize_gpu(cp.asarray(PCs), batch, output='numpy'), ref) < 1e-3
    assert rel(cp.asnumpy(harmonize_gpu(PCs, batch, output='cupy')), ref) < 1e-3
    assert rel(cp.asnumpy(harmonize_gpu(cp.asarray(PCs, dtype=cp.float64), batch)), ref) < 1e-3
    buf = cp.asarray(PCs)
    assert harmonize_gpu(buf, batch, out=buf) is buf and rel(cp.asnumpy(buf), ref) < 1e-3
    X = make_counts(n=1500)
    assert rel(cp.asnumpy(pca_gpu(X, 8, output='cupy')), pca_gpu(X, 8)) < 1e-5


def test_torch_input_output():
    torch = pytest.importorskip('torch')
    from eca_harmony.gpu import pca_gpu
    PCs, batch, _ = make_data()
    ref = harmonize_gpu(PCs, batch)
    Z = harmonize_gpu(torch.from_numpy(PCs), batch)  # CPU tensor in, CPU tensor out
    assert isinstance(Z, torch.Tensor) and not Z.is_cuda and rel(Z.numpy(), ref) < 1e-3
    if not torch.cuda.is_available():
        return
    t = torch.from_numpy(PCs).cuda()
    Z = harmonize_gpu(t, torch.from_numpy(np.unique(batch, return_inverse=True)[1]).cuda())
    assert Z.is_cuda and Z.dtype == torch.float32 and rel(Z.cpu().numpy(), ref) < 1e-3
    assert harmonize_gpu(t, batch, out=t) is t and rel(t.cpu().numpy(), ref) < 1e-3
    X = make_counts(n=1500)
    assert rel(pca_gpu(X, 8, output='torch').cpu().numpy(), pca_gpu(X, 8)) < 1e-5


def test_warmup_and_free():
    from eca_harmony.gpu import warmup, free_gpu_memory
    PCs, batch, _ = make_data()
    ref = harmonize_gpu(PCs, batch)
    free_gpu_memory()
    warmup(len(PCs), PCs.shape[1], len(np.unique(batch)), pca=True)
    assert rel(harmonize_gpu(PCs, batch), ref) < 1e-3
    warmup(background=True).join()
    assert rel(harmonize_gpu(PCs, batch), ref) < 1e-3


def test_gpu_tau_discounts_small_batches():
    # overlapping cell types (so the diversity penalty matters), two batches
    # of 3000 cells and one of 150. With 100 clusters and tau=10 the small
    # batch's theta is scaled by 1 - exp(-0.15**2) = 0.02, the others keep theirs.
    rng = np.random.default_rng(0)
    centers, offsets = rng.normal(0, 1.2, (6, 20)), rng.normal(0, 1.0, (3, 20))
    batch = np.repeat([0, 1, 2], [3000, 3000, 150])
    celltype = rng.integers(0, 6, len(batch))
    PCs = (centers[celltype] + offsets[batch] +
           rng.normal(0, 1, (len(batch), 20))).astype(np.float32)
    kw = dict(update_Y_per_block=True, max_clustering_iterations=2,
              block_proportion=0.1, num_threads=4)
    # float32 storage: run-to-run noise is ~1e-7 (half: ~2e-5), small enough to see tau's effect
    from functools import partial
    harmonize_gpu = partial(globals()['harmonize_gpu'], precision='float32')
    gpu0, cpu0 = harmonize_gpu(PCs, batch), harmonize(PCs, batch, **kw)
    assert rel(harmonize_gpu(PCs, batch, theta=0), gpu0) > 0.05    # theta matters here
    assert rel(harmonize_gpu(PCs, batch, tau=1e-6), gpu0) < 1e-5   # no discount
    gpu, cpu = harmonize_gpu(PCs, batch, tau=10), harmonize(PCs, batch, tau=10, **kw)
    # tau changes the result, mostly for the small batch, and by the same
    # amount and in the same direction as on the CPU
    dg, dc = gpu - gpu0, cpu - cpu0
    assert rel(gpu, gpu0) > 20 * rel(harmonize_gpu(PCs, batch), gpu0)
    assert np.linalg.norm(dg[batch == 2]) > np.linalg.norm(dg[batch != 2])
    assert np.corrcoef(dg[batch == 2].ravel(), dc[batch == 2].ravel())[0, 1] > 0.7
    assert rel(gpu, cpu) < 5e-3
    with pytest.raises(ValueError):
        harmonize_gpu(PCs, batch, tau=-1)


def test_gpu_correction_chunks():
    # the correction step works on chunks of cells; with tiny chunks (batches
    # spanning several of them) the result must stay the same
    PCs, batch, _ = make_data(seed=6)
    ref = harmonize_gpu(PCs, batch, seed=1)
    for chunk in (1000, 257):
        kw = dict(seed=1, correction_chunk=chunk)
        assert rel(harmonize_gpu(PCs, batch, **kw), ref) < 1e-3
        assert rel(harmonize_gpu(PCs, batch, half_transfer=True, **kw), ref) < 1e-2
        buf = PCs.copy()
        assert rel(harmonize_gpu(PCs, batch, out=buf, **kw), ref) < 1e-3


def test_gpu_precision_and_io_paths():
    # float32 / half storage x every input-output route give the same result
    from eca_harmony.gpu import half_precision_supported
    PCs, batch, celltype = make_data(seed=7)
    codes = np.unique(batch, return_inverse=True)[1]
    ref, info = harmonize_gpu(PCs, batch, seed=2, precision='float32', return_info=True)
    assert info['precision'] == 'float32'
    with pytest.raises(ValueError):
        harmonize_gpu(PCs, batch, precision='double')
    precisions = ['float32'] + (['half'] if half_precision_supported() else [])
    if 'half' not in precisions:
        with pytest.raises(ValueError):
            harmonize_gpu(PCs, batch, precision='half')
    for precision in precisions:
        tol = 1e-3 if precision == 'float32' else 5e-3
        kw = dict(seed=2, precision=precision)
        Z, info = harmonize_gpu(PCs, batch, return_info=True, **kw)
        assert info['precision'] == precision and rel(Z, ref) < tol
        assert knn_purity(Z, celltype) > 0.95
        assert rel(harmonize_gpu(PCs, batch, correction_chunk=333, **kw), ref) < tol
        assert rel(harmonize_gpu(PCs, batch, half_transfer=True, **kw), ref) < 1e-2
        assert rel(harmonize_gpu(PCs, batch, kmeans_sample=0, **kw), ref) < 0.2
        buf = PCs.copy()
        assert harmonize_gpu(buf, batch, out=buf, **kw) is buf and rel(buf, ref) < tol
        for mod in ('cupy', 'torch'):
            try:
                if mod == 'cupy':
                    import cupy as xp
                    dev, host = xp.asarray(PCs), xp.asnumpy
                else:
                    import torch
                    if not torch.cuda.is_available():
                        continue
                    dev, host = torch.as_tensor(PCs).cuda(), lambda t: t.cpu().numpy()
            except ImportError:
                continue
            assert rel(host(harmonize_gpu(dev, codes, **kw)), ref) < tol            # GPU -> GPU
            assert rel(harmonize_gpu(dev, codes, output='numpy', **kw), ref) < tol  # GPU -> host
            assert rel(host(harmonize_gpu(PCs, codes, output=mod, **kw)), ref) < tol  # host -> GPU
            for chunk in (None, 500):                                                 # in place on the GPU
                d2 = dev.copy() if mod == 'cupy' else dev.clone()
                harmonize_gpu(d2, codes, out=d2, correction_chunk=chunk, **kw)
                assert rel(host(d2), ref) < tol


def test_gpu_small_sigma_does_not_underflow():
    from eca_harmony.gpu import half_precision_supported
    from test_harmony import _far_from_centroids
    PCs, batch = _far_from_centroids()
    for precision in ['float32'] + (['half'] if half_precision_supported() else []):
        Z = harmonize_gpu(PCs, batch, sigma=0.005, num_clusters=3, precision=precision)
        assert np.isfinite(Z).all()


def test_gpu_tiles_with_many_uneven_batches():
    # 60 batches of very different sizes, some of a handful of cells: most
    # tiles of the block order are part padding, and the tile size shrinks.
    # The per-batch products must still give the CPU version's correction.
    from eca_harmony import eharmonize
    from test_harmony import _many_batches
    PCs, batch, celltype = _many_batches()
    for precision in ('float32', 'auto'):
        Z = harmonize_gpu(PCs, batch, precision=precision)
        assert np.isfinite(Z).all()
        assert knn_purity(Z, celltype) > 0.9
        cpu = eharmonize(PCs, batch, num_threads=4, precision=precision)
        # (well-separated data: both versions arrive at the same embedding)
        assert rel(Z, cpu) < 1e-2
        # the tiles in several chunks: the same result
        assert rel(harmonize_gpu(PCs, batch, precision=precision, correction_chunk=300), Z) < 2e-3


def test_gpu_needs_two_clustering_passes():
    PCs, batch, _ = make_data()
    with pytest.raises(ValueError):
        harmonize_gpu(PCs, batch, max_clustering_iterations=1)
    assert np.isfinite(harmonize_gpu(PCs, batch, max_clustering_iterations=3)).all()


@pytest.mark.parametrize('name,value', [
    ('sigma', np.nan), ('sigma', 1e-100), ('theta', np.nan), ('tau', np.inf),
    ('kmeans_tolerance', np.nan), ('max_iterations', 2**32), ('kmeans_sample', -1),
    ('num_threads', 0), ('num_clusters', 2.5)])
def test_gpu_refuses_bad_parameters(name, value):
    # max_iterations=2**32 became 0 through ctypes: no correction at all
    PCs, batch, _ = make_data(n_per=300)
    with pytest.raises((ValueError, TypeError)):
        harmonize_gpu(PCs, batch, **{name: value})


def test_gpu_no_pcs():
    with pytest.raises(ValueError):            # was a division by zero
        harmonize_gpu(np.zeros((2, 0), np.float32), np.array([0, 1]))


def _run_python(code, timeout=120, **env):
    import subprocess
    run = subprocess.run([sys.executable, '-c', code], env=subprocess_env(**env), capture_output=True,
                         text=True, timeout=timeout)
    if 'busy or unavailable' in run.stderr:   # an exclusive-process GPU, already held by this process
        pytest.skip('the GPU takes one process at a time (compute mode Exclusive_Process)')
    return run


def test_gpu_kmeans_sample_smaller_than_the_clusters():
    # the sampled blocks held fewer cells than clusters: the draw of distinct
    # initial cells never ended (in a process of its own, in case it hangs)
    run = _run_python(
        'import numpy as np; from eca_harmony.gpu import eharmonize_gpu; '
        'X = np.random.default_rng(0).normal(size=(1000, 10)).astype(np.float32); '
        'Z = eharmonize_gpu(X, np.arange(1000) % 2, num_clusters=20, '
        'block_proportion=0.01, kmeans_sample=5); print(bool(np.isfinite(Z).all()))', timeout=60)
    assert run.returncode == 0 and run.stdout.strip() == 'True', run.stderr[-500:]


def test_gpu_values_too_large_for_half():
    PCs, batch, _ = make_data(n_per=300)
    big = PCs * np.float32(1e4)
    Z, info = harmonize_gpu(big, batch, return_info=True)
    assert info['precision'] == 'float32' and np.isfinite(Z).all()
    assert rel(Z, harmonize_gpu(big, batch, precision='float32')) < 1e-4
    with pytest.raises(ValueError):
        harmonize_gpu(big, batch, precision='half')
    Z, info = harmonize_gpu(big, batch, half_transfer=True, return_info=True)
    assert np.isfinite(Z).all() and not info['half_transfer']
    from eca_harmony.gpu import half_precision_supported
    below = PCs * np.float32(16000 / np.abs(PCs).max())
    assert harmonize_gpu(below, batch, return_info=True)[1]['precision'] == \
        ('half' if half_precision_supported() else 'float32')


def test_gpu_zero_centroid():
    X = np.array([[-1.], [1.]], np.float32)    # was reported as invalid input
    assert np.array_equal(harmonize_gpu(X, np.zeros(2, int), max_iterations=1), X)


def test_gpu_out_overlapping_input():
    base = np.random.default_rng(0).normal(size=(1001, 10)).astype(np.float32)
    with pytest.raises(ValueError):
        harmonize_gpu(base[:1000], np.arange(1000) % 2, out=base[1:])


def test_gpu_on_a_nonblocking_cupy_stream():
    # the input made and the result used on the caller's (non-blocking) stream:
    # the library's work on the default stream has to be ordered with it
    cp = pytest.importorskip('cupy')
    rng = np.random.default_rng(0)
    N = 300_000
    X = rng.normal(size=(N, 50)).astype(np.float32); X[: N // 2] += 1
    b = np.arange(N) % 7
    Xg = cp.asarray(X)
    s = cp.cuda.Stream(non_blocking=True)
    for r in range(3):
        ref = cp.asnumpy(harmonize_gpu(Xg * (1 + 0.25 * r), b, seed=r))
        with s:
            W = Xg * (1 + 0.25 * r)
            for _ in range(20):
                W = W * 1.0
            Q = harmonize_gpu(W, b, seed=r) * 1.0
            s.synchronize()
        assert np.abs(cp.asnumpy(Q) - ref).max() < 1e-2


def _spin(cp):
    # a kernel that keeps its stream busy for about n clock cycles
    return cp.RawKernel('extern "C" __global__ void spin(long long n) '
                        '{ long long t = clock64(); while (clock64() - t < n) {} }', 'spin')


def _two_groups(N=100_000, d=20):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N, d)).astype(np.float32)
    X[: N // 2] += 1
    return X, np.arange(N) % 3


def test_gpu_cupy_arrays_on_the_second_gpu():
    # PCs on GPU 1, written there by a slow non-blocking stream, while GPU 0
    # is the current device: the call has to wait for that stream (not for
    # GPU 0's), the stream for the result, and GPU 0 stays the current device
    cp = pytest.importorskip('cupy')
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('needs two GPUs')
    from eca_harmony.gpu import pca_gpu
    X, b = _two_groups()
    ref = harmonize_gpu(X, b, precision='float32')
    with cp.cuda.Device(1):
        spin = _spin(cp)
        s = cp.cuda.Stream(non_blocking=True)
        src = cp.asarray(X)
        W = cp.zeros_like(src)
        cp.cuda.Device(1).synchronize()
        s.use()
        try:
            spin((1,), (1,), (np.int64(10**9),))   # on s; the input is there only after it
            W[...] = src
            with cp.cuda.Device(0):
                Q = harmonize_gpu(W, b, precision='float32')
                assert cp.cuda.runtime.getDevice() == 0
                P = pca_gpu(make_counts(n=1500), 8, output='cupy', device=1)
                assert cp.cuda.runtime.getDevice() == 0
            out = Q * 1.0                            # on s
            s.synchronize()
            assert Q.device.id == 1 and P.device.id == 1
            assert rel(cp.asnumpy(out), ref) < 1e-3
            assert rel(cp.asnumpy(P), pca_gpu(make_counts(n=1500), 8)) < 1e-5
        finally:
            cp.cuda.Stream.null.use()


def test_gpu_torch_tensors_on_the_second_gpu():
    # as above, with PyTorch's streams
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip('needs two GPUs')
    X, b = _two_groups()
    ref = harmonize_gpu(X, b, precision='float32')
    src = torch.from_numpy(X).to('cuda:1')
    W = torch.zeros_like(src)
    torch.cuda.synchronize(1)
    s = torch.cuda.Stream(device=1)
    with torch.cuda.stream(s):                       # (GPU 1 is current in here)
        torch.cuda._sleep(10**9)
        W.copy_(src)
        with torch.cuda.device(0):
            Q = harmonize_gpu(W, b, precision='float32')
            assert torch.cuda.current_device() == 0
        out = Q * 1.0
    s.synchronize()
    assert Q.device.index == 1 and rel(out.cpu().numpy(), ref) < 1e-3


def test_gpu_leaves_an_unused_gpu_alone():
    # a call on GPU 1 from a thread whose current device is GPU 0 that it never
    # used: switching back to GPU 0 would make a CUDA context (and take memory)
    # there
    code = (
        "import ctypes, numpy as np\n"
        "cu = ctypes.CDLL('libcuda.so.1'); cu.cuInit(0)\n"
        "n = ctypes.c_int(); cu.cuDeviceGetCount(ctypes.byref(n))\n"
        "if n.value < 2: print('skip'); raise SystemExit\n"
        "from eca_harmony.gpu import eharmonize_gpu\n"
        "X = np.random.default_rng(0).normal(size=(2000, 10)).astype(np.float32)\n"
        "eharmonize_gpu(X, np.arange(2000) % 2, device=1)\n"
        "act = []\n"
        "for i in range(2):\n"
        "    d, f, a = ctypes.c_int(), ctypes.c_uint(), ctypes.c_int()\n"
        "    cu.cuDeviceGet(ctypes.byref(d), i)\n"
        "    cu.cuDevicePrimaryCtxGetState(d, ctypes.byref(f), ctypes.byref(a))\n"
        "    act.append(a.value)\n"
        "print(act)\n")
    r = _run_python(code, timeout=600)
    assert r.returncode == 0, r.stderr
    if r.stdout.strip() == 'skip':
        pytest.skip('needs two GPUs')
    assert r.stdout.strip().splitlines()[-1] == '[0, 1]'


def test_gpu_host_transfers_through_few_staging_slots():
    # host input and output go through two 4 MiB pinned slots per staging
    # thread: with one thread each slot is reused several times
    X, b = _two_groups(200_000, 50)                  # 40 MB: 10 chunks
    ref = harmonize_gpu(X, b, precision='float32', num_threads=8)
    for t in (1, 3):
        assert rel(harmonize_gpu(X, b, precision='float32', num_threads=t), ref) < 1e-3
    h = [harmonize_gpu(X, b, precision='float32', half_transfer=True, num_threads=t) for t in (1, 8)]
    assert rel(h[0], h[1]) < 1e-3


def test_gpu_after_running_out_of_memory():
    # a failed buffer growth used to leave a stale capacity (a null buffer
    # passed to kernels) and a stale CUDA error (the next call failed)
    from eca_harmony.gpu import warmup
    PCs, batch, _ = make_data(n_per=300)
    ref = harmonize_gpu(PCs, batch)
    with pytest.raises(RuntimeError, match='out of memory'):
        warmup(num_cells=60_000_000, num_PCs=1000)   # ~120 GB
    for _ in range(3):
        assert rel(harmonize_gpu(PCs, batch), ref) < 1e-3


def test_gpu_error_names_the_failed_call():
    # the message says which CUDA call failed and why, not only its line
    from eca_harmony.gpu import half_precision_supported
    PCs, batch, _ = make_data(n_per=300)
    ref = harmonize_gpu(PCs, batch)
    with pytest.raises(RuntimeError, match=r'cudaSetDevice\(dev\) failed with 101 \(invalid device ordinal\)'):
        half_precision_supported(999)
    assert rel(harmonize_gpu(PCs, batch), ref) < 1e-3


def test_pca_refuses_malformed_csr_and_infinity():
    from eca_harmony.gpu import pca_gpu
    X = make_counts(n=500, g=50)
    bad = X.copy(); bad.indptr = bad.indptr.copy()
    bad.indptr[10], bad.indptr[11] = bad.indptr[11], bad.indptr[10] - 1
    with pytest.raises(ValueError):
        pca_gpu(bad, 5)
    inf = X.copy(); inf.data = inf.data.copy(); inf.data[0] = np.inf
    with pytest.raises(ValueError):
        pca_gpu(inf, 5)


def test_pca_info_has_the_scaling():
    # return_info promised each gene's mean and std, but had neither
    from eca_harmony.gpu import pca_gpu
    X = make_counts(n=500, g=50)
    _, info = pca_gpu(X, 5, return_info=True)
    dense = X.toarray().astype(np.float64)
    sd = dense.std(0, ddof=1)
    sd[sd <= 1e-12] = 1   # (the constant gene is not scaled)
    assert np.allclose(info['mean'], dense.mean(0), rtol=1e-6, atol=1e-9)
    assert np.allclose(info['std'], sd, rtol=1e-5)


def test_pca_refuses_tiny_max_value_and_wrapping_indices():
    from eca_harmony.gpu import pca_gpu
    X = make_counts(n=500, g=50)
    with pytest.raises(ValueError):   # 0 as float32: no clipping at all
        pca_gpu(X, 5, max_value=1e-50)
    bad = X.copy(); bad.indices = X.indices.astype(np.int64); bad.indices[0] = 2**32
    with pytest.raises(ValueError):   # as int32 it wrapped to column 0
        pca_gpu(bad, 5)
    bad = X.copy(); bad.data = np.empty((len(X.data), 0), np.float32)
    with pytest.raises(ValueError):   # 2-D: its len() passed, but it has no elements to read
        pca_gpu(bad, 5)


def test_torch_cpu_tensors_stay_on_the_cpu_and_others_are_refused():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('PyTorch without CUDA')
    PCs, batch, _ = make_data(n_per=300)
    ref = harmonize_gpu(PCs, batch)
    with torch.device('cuda'):   # torch's default device: the CPU result was allocated there
        Z = harmonize_gpu(torch.from_numpy(PCs), batch)
    assert Z.device.type == 'cpu' and rel(Z.numpy(), ref) < 1e-3
    with pytest.raises(ValueError):
        harmonize_gpu(torch.empty(PCs.shape, device='meta'), batch)


def test_warmup_refuses_sizes_the_native_code_cannot_take():
    from eca_harmony.gpu import warmup
    with pytest.raises(ValueError):   # ctypes truncated the block count to 0: a division by zero
        warmup(num_cells=2**32, num_PCs=1, num_clusters=1, block_proportion=2**-32)
