"""Synthetic PCs for the large-input benchmarks, made from hypomap's: every cell is a random hypomap cell plus
the shift of its (replicate, batch) pair (20 replicate "donors" per batch: 580 batches) plus noise, as for the
README's figures (the same seed: any prefix of the output is the data used there). Written to the data
directory as synthetic.npy (cells x 50 float32, ~200 bytes per cell) with synthetic_batch.npy and
synthetic_cell_type.npy, a million cells at a time.

    python make_synthetic.py --cells 400        # millions of cells (400M: 80 GB on disk)
"""
import argparse
import os

import numpy as np

from common import DATA, load


def main(cells):
    X, B, C = load('hypomap')
    N, R, nb = int(round(cells * 1e6)), 20, int(B.max()) + 1
    rng = np.random.default_rng(0)
    sd = X.std(0)
    off = rng.normal(0, 0.3, (R, nb, X.shape[1])).astype(np.float32) * sd
    out = np.lib.format.open_memmap(os.path.join(DATA, 'synthetic.npy'), 'w+', np.float32, (N, X.shape[1]))
    Bo = np.lib.format.open_memmap(os.path.join(DATA, 'synthetic_batch.npy'), 'w+', np.int32, (N,))
    Co = np.lib.format.open_memmap(os.path.join(DATA, 'synthetic_cell_type.npy'), 'w+', np.int32, (N,))
    for s in range(0, N, 1_000_000):
        n = min(1_000_000, N - s)
        src = rng.integers(0, len(X), n); rep = rng.integers(0, R, n)
        out[s:s + n] = X[src] + off[rep, B[src]] + rng.standard_normal((n, X.shape[1]), dtype=np.float32) * (0.1 * sd)
        Bo[s:s + n] = B[src] + nb * rep; Co[s:s + n] = C[src]
        if (s // 1_000_000) % 20 == 0:
            print(f'{s + n:,} cells', flush=True)
    out.flush(); Bo.flush(); Co.flush()
    print(f'done: {N:,} cells, {len(np.unique(Bo[:min(N, 5_000_000)]))}+ batches in the first 5M')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cells', type=float, default=100, help='millions of cells (default 100)')
    main(p.parse_args().cells)
