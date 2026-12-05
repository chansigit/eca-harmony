"""Argument checks shared by the CPU and the GPU interfaces."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

INT_MAX = 2**31 - 1   # the native code takes most counts as C ints
_TINY32 = float(np.finfo(np.float32).tiny)


def check_int(value: Any, name: str, lower: int,
              upper: int | None = INT_MAX) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f'{name} must be an integer, but has type '
                        f'{type(value).__name__!r}')
    value = int(value)
    if value < lower or (upper is not None and value > upper):
        hi = f'{upper:,}]' if upper is not None else '∞)'
        raise ValueError(f'{name} is {value:,}, but must be in '
                         f'[{lower:,}, {hi}')
    return value


def _in_range(v: float, lower: float, lower_open: bool, upper: float | None,
              upper_open: bool) -> bool:
    if not math.isfinite(v):
        return False
    if (v <= lower) if lower_open else (v < lower):
        return False
    # a positive parameter must stay a normal float32: 1 / it is taken
    if lower_open and lower == 0 and v < _TINY32:
        return False
    return upper is None or ((v < upper) if upper_open else (v <= upper))


def check_float(value: Any, name: str, *, lower: float, lower_open: bool,
                upper: float | None = None, upper_open: bool = False,
                allow_inf: bool = False) -> float:
    """
    A real number in the given range. NaN is refused, and so is infinity
    unless `allow_inf` (positive infinity, no upper bound). The native code
    takes these values as float32, so the value must also be in range after
    rounding to float32: 1e-100 for a positive parameter would become 0.
    """
    if isinstance(value, bool) or \
            not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f'{name} must be a number, but has type '
                        f'{type(value).__name__!r}')
    value = float(value)
    if allow_inf and upper is None and value == math.inf:
        return value
    with np.errstate(over='ignore'):
        as32 = float(np.float32(value)) if math.isfinite(value) else value
    if not _in_range(as32, lower, lower_open, upper, upper_open):
        hi = ')' if upper_open or upper is None else ']'
        top = upper if upper is not None else '∞'
        if lower_open and lower == 0:
            # (the smallest normal float32)
            rng = f'[{_TINY32:.3g}, {top}{hi}'
        else:
            rng = f'{"(" if lower_open else "["}{lower}, {top}{hi}'
        # (when rounding to float32 is what took it out of range)
        how = f' (as float32, {as32!r})' if math.isfinite(value) and \
            as32 != value and (as32 == 0 or not math.isfinite(as32) or _in_range(
                value, lower, lower_open, upper, upper_open)) else ''
        raise ValueError(f'{name} is {value}{how}, but must be a finite '
                         f'number in {rng}')
    return value
