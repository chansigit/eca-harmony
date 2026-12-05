"""Export the five real datasets of the README's benchmarks to <out>/<name>.npz: X (the cells' 50 PCs,
float32), batch (codes of obs['batch_refined']) and cell_type (codes of obs['cell_type']), keeping the cells
with both labels and finite PCs. Run where the .h5ad files are; copy the directory to the machine to test.

    python export_data.py /path/to/sjbench_bundle/stubs <out dir>
"""
import glob
import os
import sys

import h5py
import numpy as np

from common import DATASETS


def main(src, out):
    os.makedirs(out, exist_ok=True)
    for name in DATASETS:
        f = os.path.join(src, name + '.h5ad')
        with h5py.File(f, 'r') as h:
            X = np.ascontiguousarray(h['obsm/X_pca'][:], dtype=np.float32)
            B = h['obs/batch_refined/codes'][:]   # hypomap's 'batch' puts 92% of the cells in 'pooled'
            C = h['obs/cell_type/codes'][:]
        keep = (B >= 0) & (C >= 0) & np.isfinite(X).all(1)
        X, B, C = X[keep], B[keep].astype(np.int32), C[keep].astype(np.int32)
        np.savez(os.path.join(out, name + '.npz'), X=X, batch=B, cell_type=C)
        print(f'{name:22s} {len(X):>9,} cells  {X.shape[1]} PCs  {len(np.unique(B))} batches  '
              f'{len(np.unique(C))} cell types', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
