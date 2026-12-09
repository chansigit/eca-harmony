#!/bin/bash
# Builds the C entry, libeca_harmony.so (eca_harmony/eca_harmony.h):  bash build_capi.sh [output directory = build/capi]
#
# core.cpp is compiled with the flags setup.py gives the Python extension, so that the library and the Python package
# built by the same compiler for the same -march give the same bits; capi.cpp without -ffast-math and without -march
# (see there). ECA_HARMONY_MARCH as for setup.py, except that the default is -march=x86-64-v3, as for the wheels: the
# library is meant to be copied to other machines, and eca_harmony_init() only checks for what x86-64-v3 code needs.
# ECA_HARMONY_FUSED_SUMS as for setup.py too. Needs OpenMP's runtime (libgomp) where it is loaded, and nothing of Python.
set -euo pipefail
out="$(realpath -m "${1:-$(dirname "$0")/build/capi}")"
cd "$(dirname "$0")"
march="${ECA_HARMONY_MARCH--march=x86-64-v3}"
cxx="${CXX:-g++}"

# The version: the package's; a build of anything but the release's own tag also says which commit, and ".dirty" if
# the sources had uncommitted changes.
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' pyproject.toml)
if git rev-parse --git-dir > /dev/null 2>&1; then
  dirty=$(git status --porcelain -- eca_harmony build_capi.sh)
  if [ "$(git describe --tags --exact-match 2> /dev/null || true)" != "v$version" ] || [ -n "$dirty" ]; then
    version="$version+g$(git rev-parse --short HEAD)${dirty:+.dirty}"
  fi
fi

mkdir -p "$out"
# (no exceptions, no RTTI: nothing here throws, and with them the objects would ask for libstdc++)
common="-std=c++17 -g0 -fPIC -fopenmp -fvisibility=hidden -fvisibility-inlines-hidden -fno-exceptions -fno-rtti -DNDEBUG -Wall"
# (-fno-strict-overflow -O3: what Python's own build configuration puts before setup.py's flags)
$cxx $common -fno-strict-overflow -O3 -Ofast -funroll-loops -Wno-maybe-uninitialized $march -mprefer-vector-width=512 \
  ${ECA_HARMONY_FUSED_SUMS:+-DECA_HARMONY_FUSED_SUMS} -c eca_harmony/core.cpp -o "$out/core.o"
$cxx $common -O2 -DECA_HARMONY_VERSION="\"$version\"" -c eca_harmony/capi.cpp -o "$out/capi.o"
# linked as C: the library must not need libstdc++; --exclude-libs: with -ffast-math a newer glibc's vector-math
# wrappers (libmvec_nonshared.a) are linked in, and would otherwise be exported next to eca_harmony_*
${CC:-gcc} -shared -fopenmp -Wl,--no-undefined -Wl,--exclude-libs,ALL -o "$out/libeca_harmony.so" "$out/core.o" "$out/capi.o" -lm
cp eca_harmony/eca_harmony.h "$out/"
echo "$out/libeca_harmony.so: eca-harmony $version"
