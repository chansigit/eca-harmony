"""
The C entry (eca_harmony/eca_harmony.h, built by build_capi.sh) against `eharmonize`: the same code, so the same bits.

Skipped unless the library is there: build/capi/libeca_harmony.so, or the file that ECA_HARMONY_CAPI names. For the
bits to match, the library and the Python extension must come from the same compiler and the same -march
(build_capi.sh's default is -march=x86-64-v3: `ECA_HARMONY_MARCH=-march=x86-64-v3 pip install -e .`).
"""

import ctypes
import inspect
import os

import numpy as np
import pytest

from eca_harmony import eharmonize, fast
from test_harmony import make_data

LIBRARY = os.environ.get("ECA_HARMONY_CAPI") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "build",
    "capi",
    "libeca_harmony.so",
)
pytestmark = pytest.mark.skipif(
    not os.path.exists(LIBRARY), reason="libeca_harmony.so is not built (build_capi.sh)"
)

# The C entry has no BLAS path: where the Python extension finds no kernels for the CPU, the two run different code. (An
# extension built by gcc 10 asks the system's libgcc what the CPU has, and CentOS 7's knows neither FMA nor AVX-512.)
same_kernels = pytest.mark.skipif(
    fast.kernel_level() == 0,
    reason="eharmonize runs the BLAS path here, which the C entry does not have",
)

PRECISION = {"float32": 0, "half": 1, "auto": 2}


class Params(ctypes.Structure):
    _fields_ = [
        ("num_clusters", ctypes.c_int32),
        ("max_iterations", ctypes.c_int32),
        ("max_clustering_iterations", ctypes.c_int32),
        ("num_kmeans_iterations", ctypes.c_int32),
        ("kmeans_sample", ctypes.c_int64),
        ("seed", ctypes.c_uint64),
        ("block_proportion", ctypes.c_double),
        ("tolerance", ctypes.c_double),
        ("theta", ctypes.c_double),
        ("tau", ctypes.c_double),
        ("alpha", ctypes.c_double),
        ("sigma", ctypes.c_double),
        ("kmeans_tolerance", ctypes.c_double),
        ("kmeans_epochs", ctypes.c_double),
        ("precision", ctypes.c_int32),
    ]


@pytest.fixture(scope="module")
def lib():
    lib = ctypes.CDLL(LIBRARY)
    lib.eca_harmony_version.restype = ctypes.c_char_p
    lib.eca_harmony_init.restype = ctypes.c_char_p
    lib.eca_harmony_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(Params),
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    assert lib.eca_harmony_abi() == 1
    assert lib.eca_harmony_init() is None
    return lib


def run(lib, X, codes, num_batches=None, threads=4, **parameters):
    """eca_harmony_run -> (status, corrected, info, message); parameters as `eharmonize` names them."""
    p = Params()
    lib.eca_harmony_defaults(ctypes.byref(p))
    for name, value in parameters.items():
        setattr(
            p,
            name,
            PRECISION[value]
            if name == "precision"
            else value % 2**64
            if name == "seed"
            else value,
        )
    out = np.full_like(X, np.nan)
    info = np.full(4, -1, np.int32)
    message = ctypes.create_string_buffer(256)
    status = lib.eca_harmony_run(
        X.ctypes.data,
        len(X),
        X.shape[1],
        codes.ctypes.data,
        int(codes.max()) + 1 if num_batches is None else num_batches,
        ctypes.byref(p),
        threads,
        out.ctypes.data,
        info.ctypes.data,
        message,
        len(message),
    )
    return status, out, info.tolist(), message.value.decode()


def data(seed=0, **kwargs):
    PCs, batch, _ = make_data(seed=seed, **kwargs)
    # (`eharmonize` numbers the labels in sorted order; integer codes 0..B-1 are used as they are)
    codes = np.unique(batch, return_inverse=True)[1].astype(np.int32)
    return np.ascontiguousarray(PCs), codes


def test_version_and_defaults(lib):
    import importlib.metadata
    version = lib.eca_harmony_version().decode()
    try:
        assert version.startswith(importlib.metadata.version('eca-harmony'))
    except importlib.metadata.PackageNotFoundError:   # (a source tree that is not installed)
        assert version[0].isdigit()
    p = Params()
    lib.eca_harmony_defaults(ctypes.byref(p))
    for name, parameter in inspect.signature(eharmonize).parameters.items():
        if hasattr(p, name):
            expected = {"num_clusters": 0, "kmeans_sample": -1}.get(
                name, parameter.default
            )  # (None there)
            assert getattr(p, name) == (
                PRECISION[expected] if name == "precision" else expected
            ), name


@same_kernels
@pytest.mark.parametrize(
    "parameters",
    [
        dict(),
        dict(seed=0, max_iterations=100),
        dict(max_iterations=2**31 - 1, kmeans_epochs=0, num_kmeans_iterations=2**31 - 1),
        dict(precision="float32", seed=-5),
        dict(precision="half", kmeans_sample=0),
        dict(kmeans_epochs=0, num_kmeans_iterations=7, kmeans_tolerance=float("inf")),
        dict(
            kmeans_epochs=2.5, kmeans_sample=700, num_clusters=17, block_proportion=0.03
        ),
        dict(
            theta=4,
            tau=5,
            sigma=0.05,
            alpha=0.3,
            max_clustering_iterations=3,
            tolerance=float("inf"),
        ),
    ],
)
def test_same_bits_as_eharmonize(lib, parameters):
    X, codes = data(seed=2, n_per=3000, n_pcs=20)
    expected, expected_info = eharmonize(
        X, codes, num_threads=4, return_info=True, **parameters
    )
    status, out, info, message = run(lib, X, codes, **parameters)
    assert status == 0, message
    assert info[0] >= 1 and out.tobytes() == expected.tobytes()
    assert info == [
        expected_info["iterations"],
        expected_info["converged"],
        expected_info["kmeans_iterations"],
        expected_info["precision"] == "half",
    ]
    # ... whatever the number of threads
    status, out1, info1, message = run(lib, X, codes, threads=1, **parameters)
    assert status == 0, message
    assert out1.tobytes() == out.tobytes() and info1 == info


@same_kernels
def test_falls_back_to_float32_like_eharmonize(lib):
    X, codes = data(seed=3)
    X = X * 2000  # magnitudes beyond HALF_LIMIT
    expected, expected_info = eharmonize(X, codes, num_threads=4, return_info=True)
    status, out, info, message = run(lib, X, codes)
    assert status == 0, message
    assert expected_info["precision"] == "float32" and info[3] == 0
    assert out.tobytes() == expected.tobytes()
    status, _, _, message = run(lib, X, codes, precision="half")
    assert status != 0 and "too large" in message


def test_refuses_bad_input(lib):
    X, codes = data(seed=4)
    for change, words in (
        (dict(num_batches=4), "no cell has batch code 3"),  # an unused code
        (dict(num_batches=2), "batch["),  # a code out of range
        (dict(threads=0), "threads"),
        (dict(num_clusters=len(X)), "num_clusters"),
        (dict(alpha=1.0), "alpha"),
        (dict(sigma=float("nan")), "sigma"),
        (dict(theta=float("inf")), "theta"),
        (dict(max_clustering_iterations=1), "max_clustering_iterations"),
    ):
        status, _, _, message = run(lib, X, codes, **change)
        assert status != 0 and words in message, (change, message)
    bad = X.copy()
    bad[5, 3] = np.nan
    status, _, _, message = run(lib, bad, codes)
    assert status != 0 and "NaN" in message
    # out anywhere in X
    p = Params()
    lib.eca_harmony_defaults(ctypes.byref(p))
    info, message = np.zeros(4, np.int32), ctypes.create_string_buffer(256)
    for out in (X, X[len(X) - 1 :]):
        status = lib.eca_harmony_run(
            X.ctypes.data, len(X), X.shape[1], codes.ctypes.data, 3, ctypes.byref(p), 2,
            out.ctypes.data, info.ctypes.data, message, len(message),
        )  # fmt: skip
        assert status != 0 and b"overlap" in message.value
    bad = X.copy()
    bad[7] = 0
    status, _, _, message = run(lib, bad, codes)
    assert status != 0 and "all-zero row" in message
