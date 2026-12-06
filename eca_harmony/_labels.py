"""
Batch labels -> codes.

`factorize()` gives what `np.unique(labels, return_inverse=True)` gives (codes
0, 1, 2, ... in sorted label order), but without sorting the cells: on string
labels the sort costs more than the whole of Harmony (object strings of
400,000 cells: 0.2 s).
"""

from __future__ import annotations

import numpy as np

try:  # hash-based passes for strings; without the compiled module, np.unique
    from .fast import factorize_objects as _objects, factorize_rows as _rows
except ImportError:  # pragma: no cover
    _objects = _rows = None

__all__ = ['factorize']


def _dense(codes: np.ndarray, num_codes: int) -> tuple[np.ndarray, int]:
    """Non-negative integer codes -> 0..n-1 in the same order, unused ones dropped."""
    present = np.bincount(codes, minlength=num_codes) > 0
    if present.all():
        return np.ascontiguousarray(codes, dtype=np.int32), len(present)
    remap = np.cumsum(present, dtype=np.int32) - 1
    return np.ascontiguousarray(remap[codes]), int(remap[-1]) + 1


def _sorted_rank(values) -> np.ndarray:
    """
    rank[i] = position of the distinct label values[i] in sorted order; for
    labels that do not compare (such as 1 and 'A'), their order as given.
    """
    try:
        if isinstance(values, np.ndarray) and values.dtype.kind != 'O':
            order = np.argsort(values, kind='stable')
        else:
            order = sorted(range(len(values)), key=values.__getitem__)
    except TypeError:
        return np.arange(len(values), dtype=np.int32)
    rank = np.empty(len(values), np.int32)
    rank[order] = np.arange(len(values), dtype=np.int32)
    return rank


def _from_categorical(codes, categories) -> tuple[np.ndarray, int]:
    # a pandas Categorical already holds the codes; only put the categories
    # that occur into sorted order (they need not be stored sorted)
    codes = np.asarray(codes)
    if codes.ndim != 1:
        raise ValueError('batch_labels must be 1D')
    if len(codes) == 0:
        return np.empty(0, np.int32), 0
    if codes.min() < 0:
        raise ValueError('batch_labels contains missing values')
    num_categories = len(categories)
    used = np.flatnonzero(np.bincount(codes, minlength=num_categories))
    rank = _sorted_rank(np.asarray(categories)[used])
    table = np.zeros(num_categories, np.int32)
    table[used] = rank
    return np.ascontiguousarray(table[codes]), len(used)


def factorize(labels) -> tuple[np.ndarray, int]:
    """
    Labels -> (codes, number of distinct labels): the codes are 0, 1, 2, ... in
    sorted label order (labels that do not compare, such as 1 and 'A' in an
    object array: in order of first appearance), as a C-contiguous int32 array.

    Takes anything `np.asarray` does, and a pandas Categorical or categorical
    Series, whose codes are used as they are. Integers spanning a small range
    take a counting pass, strings a hash table; other types are sorted
    (`np.unique`). Missing values (None, NaN, a Categorical's -1) in string or
    categorical labels raise ValueError.
    """
    for holder in (getattr(labels, 'cat', None), labels):
        if hasattr(holder, 'codes') and hasattr(holder, 'categories'):
            return _from_categorical(holder.codes, holder.categories)
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError('batch_labels must be 1D')
    n = len(labels)
    kind = labels.dtype.kind
    if kind == 'b':
        labels, kind = labels.view(np.uint8), 'u'
    if n and kind in 'iu':
        lo, hi = int(labels.min()), int(labels.max())
        if lo >= 0 and hi < 4 * n + 1024 and np.can_cast(labels.dtype, np.intp):
            # counted as they are, without offsets: labels that already are
            # the codes 0..B-1 (int32, contiguous) are used without a copy
            return _dense(labels, hi + 1)
        if hi - lo < 4 * n + 1024:
            # the offsets in 64 bits: in the labels' own type they can wrap
            # (int8 [-128, 127]: 127 - -128 = -1)
            wide = np.uint64 if kind == 'u' else np.int64
            offsets = labels.astype(wide, copy=False) - wide(lo)
            return _dense(offsets.astype(np.intp, copy=False), hi - lo + 1)
    elif n and kind in 'US' and _rows is not None and labels.dtype.itemsize:
        labels = np.ascontiguousarray(labels)
        codes, first = _rows(labels.view(np.uint8).reshape(n, labels.dtype.itemsize))
        return np.ascontiguousarray(_sorted_rank(labels[first])[codes]), len(first)
    elif n and kind == 'O' and _objects is not None:
        codes, values = _objects(np.ascontiguousarray(labels))
        return np.ascontiguousarray(_sorted_rank(values)[codes]), len(values)
    uniq, codes = np.unique(labels, return_inverse=True)
    return np.ascontiguousarray(codes.ravel(), dtype=np.int32), len(uniq)
