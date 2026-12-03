"""
brisc's Harmony implementation (https://github.com/briscverse/brisc, MIT
license, (c) Michael Wainberg and Keon Arbabi), kept as the reference for
benchmarks and tests. Not part of the public interface: use
`eca_harmony.eharmonize`.

    from eca_harmony._brisc import harmonize as brisc_harmonize
"""
from .api import brisc_harmonize as harmonize

__all__ = ['harmonize']
