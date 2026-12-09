# Simplified from brisc's setup.py: a single build (no per-ISA variants),
# same compiler flags, tuned for the build machine's CPU by default.
import os
import sys
import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

windows = sys.platform == 'win32'
mac = sys.platform == 'darwin'

if windows:
    compile_args = ['/O2', '/fp:fast', '/std:c++17', '/openmp:llvm',
                    '/Zc:__cplusplus']
    link_args = []
elif mac:
    omp_base = os.environ.get('OMP_PREFIX') or os.environ.get('PREFIX') or \
        '/opt/homebrew/opt/libomp'
    compile_args = ['-O3', '-ffast-math', '-std=c++17', '-g0',
                    '-Xpreprocessor', '-fopenmp', f'-I{omp_base}/include']
    link_args = ['-lomp', f'-L{omp_base}/lib', f'-Wl,-rpath,{omp_base}/lib']
else:
    compile_args = ['-Ofast', '-funroll-loops', '-std=c++17', '-g0',
                    '-fopenmp', '-fvisibility=hidden',
                    '-fvisibility-inlines-hidden', '-Wno-maybe-uninitialized']
    link_args = ['-fopenmp']
# Target the build machine's CPU by default (AVX2/AVX-512 where available).
# Set ECA_HARMONY_MARCH to another flag (e.g. "-march=x86-64-v3"), or to an
# empty string for a portable baseline build, e.g. when building wheels to
# run on other machines.
march = os.environ.get('ECA_HARMONY_MARCH', os.environ.get(
    'BRISC_HARMONY_MARCH', '' if windows else '-march=native'))
if march:
    compile_args.append(march)
# Set ECA_HARMONY_FUSED_SUMS to fuse each square into the addition (FMA) in
# core.cpp's short sums of squares, as the wheels for glibc 2.17 always did
# (see the top of core.cpp); the result differs in the last digits.
fused = [('ECA_HARMONY_FUSED_SUMS', None)] if os.environ.get(
    'ECA_HARMONY_FUSED_SUMS') else []

# fast (core.cpp): let the compiler use 512-bit vectors (16 exp() per call) where the
# target has AVX-512; without it the flag changes nothing. x86 gcc/clang only.
import platform
wide = ['-mprefer-vector-width=512'] if not windows and not mac and \
    platform.machine() in ('x86_64', 'AMD64') else []

extensions = [
    # (fast: the algorithm is core.cpp, which the C entry is built from too, see build_capi.sh)
    Extension(f'eca_harmony.{name}', [f'eca_harmony/{name}.pyx'] +
              (['eca_harmony/core.cpp'] if name == 'fast' else []),
              include_dirs=[np.get_include(), 'eca_harmony'],
              depends=['eca_harmony/gemm_kernels.h', 'eca_harmony/gemm_isa.inc',
                       'eca_harmony/gemm_tile.inc', 'eca_harmony/core.h'],
              define_macros=[('NPY_NO_DEPRECATED_API',
                              'NPY_1_17_API_VERSION')] + fused,
              extra_compile_args=compile_args + (wide if name == 'fast' else []),
              extra_link_args=link_args, language='c++')
    for name in ('cyutils', 'brisc_kernel', 'kmeans', 'fast')]

setup(ext_modules=cythonize(extensions, compiler_directives={
    'language_level': '3', 'boundscheck': False, 'wraparound': False,
    'cdivision': True, 'initializedcheck': False,
    'warn.undeclared': False}))
