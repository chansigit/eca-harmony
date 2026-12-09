// GPU Harmony (brisc-style, centroids updated after every block of cells).
//
// hg_run(): takes PCs (host or device memory) + integer batch codes, returns
// the corrected embedding in a host or device array. Everything in between
// runs on the GPU: k-means initialisation, block-wise soft clustering with the
// diversity penalty, ridge correction, cold start.
// hg_pca(): chunked PCA of a sparse (CSR) cells x genes matrix, see below.
//
// Layout on the device
//   "block order": a random permutation of the cells, cut into blocks; inside
//       each block the cells are sorted by batch, and every batch starts on a
//       multiple of t rows ("tiles" of t rows; a batch's last tile is filled up
//       with padding rows: all zeros, batch code and cell index -1). Z (the
//       normalised PCs), lab and the per-cell scratch are stored in this
//       order. Because each tile holds cells of one batch, the per-batch
//       products of the correction (R_b^T P_b, P_b - R_b W_b) are one batched
//       cuBLAS call for all the batches of a block.
//   The PCs themselves stay in the caller's order (the caller's device array
//       or the upload buffer); a chunk of tiles of them is gathered at a time.
//   The soft assignments R (cells x clusters) exist for one block at a time.
//       The ridge correction is fitted on the sums of the pass before the
//       last and applied, block by block, in the last pass of an iteration.
// Device memory per cell: Z (d floats or halfs) + 5 ints/floats + R for one
// block (K / 10 with 10% blocks), all times about 1.05 for the padding, plus
// d floats for the uploaded PCs when the input is host memory.
// Matrices are row-major; cuBLAS (column-major) sees their transposes.

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <thread>
#ifdef __F16C__
#include <immintrin.h>
#endif
#include <vector>

#define WSUM(v) for (int o_ = 16; o_ > 0; o_ >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o_);
#define WMAX(v) for (int o_ = 16; o_ > 0; o_ >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o_));

// ---------------------------------------------------------------- kernels

// Z and R are stored as float or as __half (see "precision" below); the
// kernels that touch them are templates over the element type.
__device__ inline float tof(float x) { return x; }
__device__ inline float tof(__half x) { return __half2float(x); }
__device__ inline void put(float* p, float v) { *p = v; }
__device__ inline void put(__half* p, float v) { *p = __float2half(v); }

__global__ void k_tohalf(const float* x, __half* y, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// Elements j and j + 1 of a row as float, and stores of them; with P as one
// access (the row aligned to two elements), without just element j.
template <bool P> __device__ inline float2 get2(const float* p) { return P ? *(const float2*)p : make_float2(*p, 0.f); }
template <bool P> __device__ inline float2 get2(const __half* p) {
    return P ? __half22float2(*(const __half2*)p) : make_float2(__half2float(*p), 0.f);
}
template <bool P> __device__ inline void put2(float* p, float x, float y) { if (P) *(float2*)p = make_float2(x, y); else *p = x; }
template <bool P> __device__ inline void put2(__half* p, float x, float y) {
    if (P) *(__half2*)p = __floats2half2_rn(x, y); else *p = __float2half(x);
}

// Half precision is used only for PCs below this in magnitude: the float16
// copies of the PCs and the corrections (up to about twice as large) stay
// finite. (HALF_LIMIT in api.py, the same for the CPU.)
const float HALF_LIMIT = 16384.f;

// One warp per row: dst[didx[i]] = src[sidx[i]] (optionally L2-normalised).
// An index of -1 marks a padding row (see "Layout"). With P (w even, both
// arrays aligned to two elements) each lane moves pairs of elements: on rows
// of 50 that is 15-20% faster.
template <class S, class D, bool P>
__global__ void k_rows(const S* src, const int* sidx, D* dst, const int* didx,
                       int n, int w, int normalize, int* bad) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
    if (didx && didx[i] < 0) return;           // a padding row: nowhere to go
    D* o = dst + (size_t)(didx ? didx[i] : i) * w;
    const int j0 = P ? 2 * lane : lane, step = P ? 64 : 32;
    if (sidx && sidx[i] < 0) {                 // ... or nothing to fetch: zeros
        for (int j = j0; j < w; j += step) put2<P>(&o[j], 0.f, 0.f);
        return;
    }
    const S* s = src + (size_t)(sidx ? sidx[i] : i) * w;
    float inv = 1.f;
    if (normalize) {
        float q = 0, m = 0;
        for (int j = j0; j < w; j += step) {
            float2 v = get2<P>(&s[j]); q += v.x * v.x + v.y * v.y; m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y)));
        }
        WSUM(q)
        // normalize == 1: the input, where a zero or non-finite row is an error
        // (bit 1 of *bad) and a value too large for half precision is noted (bit 2);
        // 2: corrected rows, among them padding rows (zeros, which stay zeros)
        if (normalize == 1) {
            WMAX(m)
            if (lane == 0 && !(q > 0.f && q < 3.0e38f)) atomicOr(bad, 1);
            if (lane == 0 && m >= HALF_LIMIT) atomicOr(bad, 2);
        }
        inv = q > 0.f ? rsqrtf(q) : 0.f;
    }
    for (int j = j0; j < w; j += step) { float2 v = get2<P>(&s[j]); put2<P>(&o[j], v.x * inv, v.y * inv); }
}

// dst[didx[i]] = half(src[i]), one warp per row.
__global__ void k_rows_to_half(const float* src, __half* dst, const int* didx, int n, int w) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
    if (didx[i] < 0) return;
    const float* s = src + (size_t)i * w; __half* o = dst + (size_t)didx[i] * w;
    for (int j = lane; j < w; j += 32) o[j] = __float2half(s[j]);
}

// counts[block * B + batch]: how many cells of each batch each block holds.
__global__ void k_count(const int* lab, int* counts, int n, int bs, int B) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&counts[(size_t)(i / bs) * B + lab[i]], 1);
}

// The block order with its padding, from the order without: row r is
// src[tfirst[r / t] + r % t] if r % t < tn[r / t] (tile r / t holds tn cells,
// the first of them at position tfirst), else -1. One thread per row.
__global__ void k_padidx(const int* src, int* dst, const int* tfirst, const int* tn, int n, int t) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    int tile = r / t, off = r - tile * t;
    dst[r] = off < tn[tile] ? src[tfirst[tile] + off] : -1;
}

// W[batch of tile] += the tile's sums R^T P (K x d each). One thread per entry.
__global__ void k_tsum(const float* Tt, const int* tbatch, float* W, int ntiles, int Kd) {
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int tile = (int)(g / Kd), x = (int)(g - (long long)tile * Kd);
    if (tile >= ntiles) return;
    atomicAdd(&W[(size_t)tbatch[tile] * Kd + x], Tt[(size_t)tile * Kd + x]);
}

// The soft assignments of a block of cells. On entry R holds the dot products
// z.y; on exit R = softmax((2/sigma)(z.y - 1) + L[batch]). The exponents are
// taken relative to the cell's largest one, so that the largest term is exp(0)
// and a row cannot underflow to all zeros when sigma is small. Optionally
// writes the per-cell k-means and entropy terms of the objective. Also
// accumulates the column sums of the new R (as stored: what is stored is what
// is counted) per (block of cells, batch) into O. Padding rows (lab -1) get
// zeros and count for nothing.
//
// K <= 128: one warp per cell, CPW consecutive cells per warp; lane l holds
// elements 4l .. 4l+3 of the row, in registers. With VEC (K % 4 == 0) they are
// one 8-byte access of a half row or 16 bytes of a float row. A warp keeps its
// column sums in registers while its cells share one key (cells are sorted by
// batch inside a block of cells) and adds them to O when the key changes; the
// warps of a CUDA block merge theirs in shared memory at the end.
template <bool VEC> __device__ inline void load4(const __half* p, int nv, float* v) {
    if (VEC) {
        if (nv == 0) return;
        uint2 u = *(const uint2*)p;
        float2 a = __half22float2(*(const __half2*)&u.x), b = __half22float2(*(const __half2*)&u.y);
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else
        for (int q = 0; q < 4; q++) if (q < nv) v[q] = __half2float(p[q]);
}
template <bool VEC> __device__ inline void load4(const float* p, int nv, float* v) {
    if (VEC) {
        if (nv == 0) return;
        float4 u = *(const float4*)p; v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else
        for (int q = 0; q < 4; q++) if (q < nv) v[q] = p[q];
}
// stores v[0 .. nv) and returns in r the values as stored
template <bool VEC> __device__ inline void store4(__half* p, int nv, const float* v, float* r) {
    if (VEC) {
        if (nv == 0) return;
        __half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u; u.x = *(unsigned*)&a; u.y = *(unsigned*)&b; *(uint2*)p = u;
        float2 x = __half22float2(a), y = __half22float2(b); r[0] = x.x; r[1] = x.y; r[2] = y.x; r[3] = y.y;
    } else
        for (int q = 0; q < 4; q++) if (q < nv) { __half h = __float2half(v[q]); p[q] = h; r[q] = __half2float(h); }
}
template <bool VEC> __device__ inline void store4(float* p, int nv, const float* v, float* r) {
    if (VEC) {
        if (nv == 0) return;
        *(float4*)p = make_float4(v[0], v[1], v[2], v[3]);
    } else
        for (int q = 0; q < 4; q++) if (q < nv) p[q] = v[q];
    for (int q = 0; q < 4; q++) r[q] = v[q];
}
template <class T, bool VEC, int CPW>
__global__ void k_softmax(T* R, const float* L, const int* lab, float* okm, float* oen,
                          float* O, int n, int K, int B, int bs, float c, int useL, int want) {
    extern __shared__ float sh[];
    const int W = blockDim.x >> 5, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int* shk = (int*)(sh + W * K);                        // each warp's last key
    const int nv = max(0, min(4, K - 4 * lane));          // elements this lane holds
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int ck = -1;                                          // the key acc belongs to
    const long long first = ((long long)blockIdx.x * W + w) * CPW;
    #pragma unroll 1
    for (int ci = 0; ci < CPW; ci++) {
        if (first + ci >= n) break;
        const int i = (int)(first + ci), li = lab[i];
        T* r = R + (size_t)i * K + 4 * lane;
        float d[4] = {0.f, 0.f, 0.f, 0.f}, l[4] = {0.f, 0.f, 0.f, 0.f}, st[4];
        if (li < 0) {   // a padding row: all zeros
            store4<VEC>(r, nv, d, st);
            if (want && lane == 0) { okm[i] = 0.f; oen[i] = 0.f; }
            continue;
        }
        load4<VEC>(r, nv, d);
        if (useL) load4<VEC>(L + (size_t)li * K + 4 * lane, nv, l);
        const int key = (i / bs) * B + li;
        if (key != ck) {
            if (ck >= 0)
                for (int q = 0; q < 4; q++) if (q < nv) atomicAdd(&O[(size_t)ck * K + 4 * lane + q], acc[q]);
            for (int q = 0; q < 4; q++) acc[q] = 0.f;
            ck = key;
        }
        float a[4], m = -3.0e38f;
        #pragma unroll
        for (int q = 0; q < 4; q++) { a[q] = c * (d[q] - 1.f) + l[q]; if (q < nv) m = fmaxf(m, a[q]); }
        WMAX(m)
        float e[4], s = 0, km = 0, en = 0;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            const float x = q < nv ? __expf(a[q] - m) : 0.f;
            e[q] = x; s += x; km += x * (1.f - d[q]); en += x * (a[q] - m);
        }
        WSUM(s)
        const float inv = 1.f / s;
        #pragma unroll
        for (int q = 0; q < 4; q++) e[q] *= inv;
        store4<VEC>(r, nv, e, st);
        for (int q = 0; q < 4; q++) if (q < nv) acc[q] += st[q];
        if (want) {
            WSUM(km) WSUM(en)
            if (lane == 0) { okm[i] = km * inv; oen[i] = en * inv - __logf(s); }
        }
    }
    for (int q = 0; q < 4; q++) if (q < nv) sh[w * K + 4 * lane + q] = acc[q];
    if (lane == 0) shk[w] = ck;
    __syncthreads();
    for (int j = threadIdx.x; j < K; j += blockDim.x) {   // runs of equal keys over the warps
        float run = 0.f; int rk = -1;
        for (int u = 0; u < W; u++) {
            const int k = shk[u];
            if (k < 0) continue;
            if (k != rk) { if (rk >= 0) atomicAdd(&O[(size_t)rk * K + j], run); run = 0.f; rk = k; }
            run += sh[u * K + j];
        }
        if (rk >= 0) atomicAdd(&O[(size_t)rk * K + j], run);
    }
}

// K > 128: one warp per cell, a few cells per CUDA block (see sgrid); the
// column sums of the cells whose key is that of the block's first cell are
// summed in shared memory and flushed once, the others go to O directly.
template <class T>
__global__ void k_softmax_wide(T* R, const float* L, const int* lab, float* okm, float* oen,
                               float* O, int n, int K, int B, int bs, float c, int useL, int want) {
    extern __shared__ float sh[];
    for (int j = threadIdx.x; j < K; j += blockDim.x) sh[j] = 0;
    __syncthreads();
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    int i0 = (int)(((long long)blockIdx.x * blockDim.x) >> 5);
    int key0 = i0 < n && lab[i0] >= 0 ? (i0 / bs) * B + lab[i0] : -1;
    if (i < n && lab[i] < 0) {   // a padding row: all zeros
        T* r = R + (size_t)i * K;
        for (int j = lane; j < K; j += 32) put(&r[j], 0.f);
        if (want && lane == 0) { okm[i] = 0.f; oen[i] = 0.f; }
    } else if (i < n) {
        T* r = R + (size_t)i * K;
        const float* l = useL ? L + (size_t)lab[i] * K : nullptr;
        int key = (i / bs) * B + lab[i];
        float* og = O + (size_t)key * K;
        float s = 0, km = 0, en = 0, inv, m = -3.0e38f;
        for (int j = lane; j < K; j += 32) m = fmaxf(m, c * (tof(r[j]) - 1.f) + (useL ? l[j] : 0.f));
        WMAX(m)
        for (int j = lane; j < K; j += 32) {
            float d = tof(r[j]), a = c * (d - 1.f) + (useL ? l[j] : 0.f) - m, x = __expf(a);
            put(&r[j], x); s += x; km += x * (1.f - d); en += x * a;
        }
        WSUM(s)
        inv = 1.f / s;
        for (int j = lane; j < K; j += 32) {
            put(&r[j], tof(r[j]) * inv);
            float v = tof(r[j]);
            if (key == key0) atomicAdd(&sh[j], v); else atomicAdd(&og[j], v);
        }
        if (want) {
            WSUM(km) WSUM(en)
            if (lane == 0) { okm[i] = km * inv; oen[i] = en * inv - __logf(s); }
        }
    }
    __syncthreads();
    if (key0 >= 0)
        for (int j = threadIdx.x; j < K; j += blockDim.x) atomicAdd(&O[(size_t)key0 * K + j], sh[j]);
}

// One tensor-core product of a 16 x 16 tile of A (row-major, half) and a 16 x 8
// tile of B (column-major, half) added to a 16 x 8 tile of C (float). Lane l
// holds, with g = l / 4 and t = l % 4: a = rows g, g + 8 x columns 2t, 2t + 1
// (a[0], a[1]) and 2t + 8, 2t + 9 (a[2], a[3]); b = rows 2t, 2t + 1 (b[0]) and
// 2t + 8, 2t + 9 (b[1]) x column g; c = rows g (c[0], c[1]), g + 8 (c[2], c[3])
// x columns 2t, 2t + 1. Compute capability 7.5 does it as two 16 x 8 x 8 products.
__device__ inline void mma16816(float* c, const unsigned* a, const unsigned* b) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#elif __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}
// the same with columns 2t, 2t + 1 of A and rows 2t, 2t + 1 of B only (k = 8)
__device__ inline void mma1688(float* c, unsigned a0, unsigned a1, unsigned b0) {
#if __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// k_softmax with the dot products taken here: on exit R = softmax((2/sigma)
// (Z Y^T - 1) + L[batch]), with the same per-cell terms and column sums. Half
// storage, 8 (NT - 1) < K <= 8 NT <= 128, d <= FUSED_DMAX; compute capability
// 7.5 or later (see fused_ok). The products stay in float (the separate product rounds them to
// half before the softmax).
//
// Each warp takes a run of tiles of 16 consecutive cells (the CUDA blocks
// split the cells into consecutive runs, and the warps of a block split its
// run likewise). Per tile it copies the tile's rows of Z to shared memory,
// takes the 16 x K products with Y (staged in shared memory as half, once per
// CUDA block) on the tensor cores, and does the softmax on them where they
// are, in registers: lane (g, t) holds rows g and g + 8, columns 8j + 2t and
// 8j + 2t + 1 of every 8-column tile j, so a row is spread over four lanes.
// The rows of R go out through shared memory (in the space Z had), in 16-byte
// stores; from there the warp also adds them up per column, as k_softmax does
// (in registers while the key stays the same, a lane per two or four columns).
template <int NT>
__global__ void __launch_bounds__(512, 1)
k_dotsoftmax(const __half* Z, const float* Y, __half* R, const float* L, const int* lab, float* okm, float* oen,
             float* O, int n, int d, int K, int B, int bs, float c, int useL, int want) {
#if __CUDA_ARCH__ >= 750   // (for the PTX of older devices, which never run it, an empty kernel)
    extern __shared__ __align__(16) unsigned smw[];
    const int W = blockDim.x >> 5, w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int ks = (d + 15) >> 4, dw = 8 * ks + 4;        // k-steps; words per staged row (conflict-free)
    const int tw = (max(16 * dw, 8 * K) + 3) & ~3;          // words of a warp's staging area
    unsigned* sy = smw;                                     // Y: 8 NT rows of dw words
    unsigned* sz = sy + 8 * NT * dw + w * tw;               // this warp's Z tile, then R tile
    float* sc = (float*)(smw + 8 * NT * dw + W * tw);       // per warp: column sums ...
    int* shk = (int*)(sc + W * K);                          // ... and their key
    const int tiles = (n + 15) >> 4;
    const long long nw = (long long)gridDim.x * W, gw = (long long)blockIdx.x * W + w;
    const int tb = (int)(gw * tiles / nw), te = (int)((gw + 1) * tiles / nw);
    // The rows of Z: with d even and at most 64 (a word, two halves, per lane
    // and row), the next tile's are fetched into registers while the warp is
    // busy with the current one (the first while Y is staged).
    const bool zreg = (d & 1) == 0 && d <= 64;
    unsigned zr[16];
    auto fetch = [&](int tile) {
        const int i0 = tile * 16, nr = min(16, n - i0), hd = d >> 1;
        const unsigned* src = (const unsigned*)(Z + (size_t)i0 * d);
        #pragma unroll
        for (int r = 0; r < 16; r++) zr[r] = r < nr && lane < hd ? src[r * hd + lane] : 0u;
    };
    if (zreg && tb < te) fetch(tb);
    // Y as half, zero-padded; four rows at a time per warp, three words per lane (dw <= 68)
    for (int r0 = 4 * w; r0 < 8 * NT; r0 += 4 * W) {
        float v[4][3][2];
        #pragma unroll
        for (int u = 0; u < 4; u++)
            #pragma unroll
            for (int q = 0; q < 3; q++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int r = r0 + u, k = 2 * (lane + 32 * q) + e;
                    v[u][q][e] = r < K && k < d ? Y[(size_t)r * d + k] : 0.f;
                }
        #pragma unroll
        for (int u = 0; u < 4; u++)
            #pragma unroll
            for (int q = 0; q < 3; q++) {
                const int r = r0 + u, x = lane + 32 * q;
                if (r < 8 * NT && x < dw) {
                    __half2 h = __floats2half2_rn(v[u][q][0], v[u][q][1]);
                    sy[r * dw + x] = *(unsigned*)&h;
                }
            }
    }
    __syncthreads();

    // column sums: lane's columns 2 lane + {0, 1, 64, 65} (K even) or lane + {0, 32, 64, 96}
    const bool ev = (K & 1) == 0;
    int col4[4];
    #pragma unroll
    for (int q = 0; q < 4; q++) col4[q] = ev ? 2 * lane + (q & 1) + 64 * (q >> 1) : lane + 32 * q;
    float cs[4] = {0.f, 0.f, 0.f, 0.f};
    int ck = -1;                                            // the key cs belongs to (the same in all lanes)
    auto flush = [&]() {
        if (ck >= 0)
            #pragma unroll
            for (int q = 0; q < 4; q++) if (col4[q] < K) atomicAdd(&O[(size_t)ck * K + col4[q]], cs[q]);
        cs[0] = cs[1] = cs[2] = cs[3] = 0.f;
    };
    for (int tile = tb; tile < te; tile++) {
        const int i0 = tile * 16, nr = min(16, n - i0);
        const int li0 = g < nr ? lab[i0 + g] : -1, li1 = g + 8 < nr ? lab[i0 + g + 8] : -1;
        // the keys of the rows, row r's in lane r (for the column sums)
        const int ir = i0 + (lane & 15), lr = (lane & 15) < nr ? lab[ir] : -1;
        const int kr = lr >= 0 ? (ir / bs) * B + lr : -1;
        // the tile's rows of Z (consecutive in memory), rows past n as zeros
        if (zreg) {
            if (lane < (d >> 1))
                #pragma unroll
                for (int r = 0; r < 16; r++) sz[r * dw + lane] = zr[r];
            if (tile + 1 < te) fetch(tile + 1);
        } else if ((d & 1) == 0) {
            const unsigned* src = (const unsigned*)(Z + (size_t)i0 * d);
            const int hd = d >> 1;
            for (int k = lane; k < hd; k += 32) {
                unsigned v[16];
                #pragma unroll
                for (int r = 0; r < 16; r++) v[r] = r < nr ? src[r * hd + k] : 0u;
                #pragma unroll
                for (int r = 0; r < 16; r++) sz[r * dw + k] = v[r];
            }
        } else {
            const unsigned short* src = (const unsigned short*)(Z + (size_t)i0 * d);
            unsigned short* s16 = (unsigned short*)sz;
            for (int k = lane; k < d; k += 32)
                for (int r = 0; r < 16; r++) s16[2 * r * dw + k] = r < nr ? src[r * d + k] : (unsigned short)0;
        }
        __syncwarp();
        float acc[NT][4];
        #pragma unroll
        for (int j = 0; j < NT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        // k-steps of 16 columns of Z, the last of 8 if that is enough
        const int k8 = d - 16 * (ks - 1) <= 8;
        for (int s = 0; s < ks; s++) {
            const unsigned* za = sz + 8 * s + t;
            unsigned a[4] = {za[g * dw], za[(g + 8) * dw], za[g * dw + 4], za[(g + 8) * dw + 4]};
            if (s == ks - 1) {   // columns from d on are not Z's (Y is zero there, this is for NaN)
                const int k0 = 16 * s + 2 * t;
                const unsigned m0 = k0 >= d ? 0u : k0 + 1 >= d ? 0xffffu : ~0u;
                const unsigned m1 = k0 + 8 >= d ? 0u : k0 + 9 >= d ? 0xffffu : ~0u;
                a[0] &= m0; a[1] &= m0; a[2] &= m1; a[3] &= m1;
            }
            const unsigned* yb = sy + g * dw + 8 * s + t;
            if (s == ks - 1 && k8) {
                #pragma unroll
                for (int j = 0; j < NT; j++) mma1688(acc[j], a[0], a[1], yb[8 * j * dw]);
            } else {
                #pragma unroll
                for (int j = 0; j < NT; j++) {
                    const unsigned b[2] = {yb[8 * j * dw], yb[8 * j * dw + 4]};
                    mma16816(acc[j], a, b);
                }
            }
        }
        __syncwarp();   // all of Z read: the space takes R now

        // the softmax of rows g (h = 0) and g + 8 (h = 1), in base 2: with
        // a2 = log2(e) a, exp(a - m) = 2^(a2 - m2). Only the last column tile
        // can have columns from K on (they get a2 = -inf, so 2^.. = 0).
        __half* sr = (__half*)sz;
        const float LOG2E = 1.4426950408889634f, cl = c * LOG2E;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = g + 8 * h, i = i0 + r;
            const int li = h ? li1 : li0;
            float a2[NT][2];   // first the row's penalty terms (any row's for a padding row: it ends as zeros)
            if (useL) {
                const float* l = L + (size_t)max(li, 0) * K;
                #pragma unroll
                for (int j = 0; j < NT; j++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) a2[j][e] = l[j < NT - 1 ? 8 * j + 2 * t + e : min(8 * j + 2 * t + e, K - 1)];
            } else {
                #pragma unroll
                for (int j = 0; j < NT; j++) a2[j][0] = a2[j][1] = 0.f;
            }
            float m0 = -3.0e38f, m1 = -3.0e38f;
            #pragma unroll
            for (int j = 0; j < NT; j++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = fmaf(cl, acc[j][2 * h + e], fmaf(a2[j][e], LOG2E, -cl));
                    if (j == NT - 1 && 8 * j + 2 * t + e >= K) v = -INFINITY;
                    a2[j][e] = v;
                    if (e) m1 = fmaxf(m1, v); else m0 = fmaxf(m0, v);
                }
            float m = fmaxf(m0, m1);
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            // s = sum x, kd = sum x d, en = sum x (a2 - m2), x = 2^(a2 - m2)
            float s2[2] = {0.f, 0.f}, kd2[2] = {0.f, 0.f}, en2[2] = {0.f, 0.f};
            #pragma unroll
            for (int j = 0; j < NT; j++)
                #pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float y = a2[j][e] - m;
                    float x;
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"(y));
                    s2[e] += x; kd2[e] = fmaf(x, acc[j][2 * h + e], kd2[e]);
                    en2[e] = fmaf(x, j == NT - 1 && 8 * j + 2 * t + e >= K ? 0.f : y, en2[e]);
                    acc[j][2 * h + e] = x;
                }
            float s = s2[0] + s2[1], kd = kd2[0] + kd2[1], en = en2[0] + en2[1];
            #pragma unroll
            for (int o = 1; o <= 2; o <<= 1) {
                s += __shfl_xor_sync(0xffffffffu, s, o);
                kd += __shfl_xor_sync(0xffffffffu, kd, o);
                en += __shfl_xor_sync(0xffffffffu, en, o);
            }
            const float inv = li >= 0 ? __fdividef(1.f, s) : 0.f;   // s >= 1; a padding row: zeros
            if (r < nr && want && t == 0) {
                okm[i] = li >= 0 ? 1.f - kd * inv : 0.f;
                oen[i] = li >= 0 ? (en * inv - __log2f(s)) * 0.6931471805599453f : 0.f;
            }
            if (ev) {
                #pragma unroll
                for (int j = 0; j < NT; j++) {
                    const int col = 8 * j + 2 * t;
                    if (j < NT - 1 || col < K)
                        *(__half2*)&sr[r * K + col] = __floats2half2_rn(acc[j][2 * h] * inv, acc[j][2 * h + 1] * inv);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < NT; j++)
                    #pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int col = 8 * j + 2 * t + e;
                        if (j < NT - 1 || col < K) sr[r * K + col] = __float2half(acc[j][2 * h + e] * inv);
                    }
            }
        }
        __syncwarp();
        {   // the tile of R: nr K consecutive halves, at a multiple of 16 K halves (32 bytes)
            const int nh = nr * K, n16 = nh >> 3;
            const uint4* s4 = (const uint4*)sr;
            uint4* d4 = (uint4*)(R + (size_t)i0 * K);
            for (int x = lane; x < n16; x += 32) d4[x] = s4[x];
            for (int x = 8 * n16 + lane; x < nh; x += 32) R[(size_t)i0 * K + x] = sr[x];
        }
        {   // its column sums (rows past n and padding rows are zeros in sr)
            const unsigned valid = __ballot_sync(0xffffffffu, kr >= 0) & 0xffffu;
            const int k0 = valid ? __shfl_sync(0xffffffffu, kr, __ffs(valid) - 1) : -1;
            if (__all_sync(0xffffffffu, kr < 0 || kr == k0)) {   // one key (or none): all 16 rows at once
                if (k0 >= 0) {
                    if (k0 != ck) { flush(); ck = k0; }
                    float p[4] = {0.f, 0.f, 0.f, 0.f};
                    if (ev) {
                        #pragma unroll
                        for (int r = 0; r < 16; r++)
                            #pragma unroll
                            for (int q = 0; q < 4; q += 2)
                                if (col4[q] < K) {
                                    const float2 f = __half22float2(*(const __half2*)&sr[r * K + col4[q]]);
                                    p[q] += f.x; p[q + 1] += f.y;
                                }
                    } else {
                        #pragma unroll
                        for (int r = 0; r < 16; r++)
                            #pragma unroll
                            for (int q = 0; q < 4; q++) if (col4[q] < K) p[q] += __half2float(sr[r * K + col4[q]]);
                    }
                    #pragma unroll
                    for (int q = 0; q < 4; q++) cs[q] += p[q];
                }
            } else {
                for (int r = 0; r < nr; r++) {
                    const int key = __shfl_sync(0xffffffffu, kr, r);
                    if (key < 0) continue;
                    if (key != ck) { flush(); ck = key; }
                    #pragma unroll
                    for (int q = 0; q < 4; q++) if (col4[q] < K) cs[q] += __half2float(sr[r * K + col4[q]]);
                }
            }
        }
        __syncwarp();
    }

    // the warps' column sums, over the CUDA block
    #pragma unroll
    for (int q = 0; q < 4; q++) if (col4[q] < K) sc[w * K + col4[q]] = cs[q];
    if (lane == 0) shk[w] = ck;
    __syncthreads();
    for (int j = threadIdx.x; j < K; j += blockDim.x) {   // runs of equal keys over the warps
        float run = 0.f; int rk = -1;
        for (int u = 0; u < W; u++) {
            const int k = shk[u];
            if (k < 0) continue;
            if (k != rk) { if (rk >= 0) atomicAdd(&O[(size_t)rk * K + j], run); run = 0.f; rk = k; }
            run += sc[u * K + j];
        }
        if (rk >= 0) atomicAdd(&O[(size_t)rk * K + j], run);
    }
#endif
}

// Bookkeeping between two block updates, one warp per cluster k (lanes
// stride over batches, then over PCs).
//  - fold the block just updated (prev) into O and Ysum, refresh Y
//  - take the next block's own contribution out of O/E and compute its
//    log diversity penalty L = theta[b] * log((E+1)/(O+E+1))
__global__ void k_between(float* O, float* Onew, float* Oprev, const float* Onext, float* L,
                          const float* Prb, float* Ysum, const float* Ynew, float* Yprev,
                          float* Y, int B, int K, int d, const float* Th) {
    int t = blockIdx.x * blockDim.x + threadIdx.x, k = t >> 5, lane = t & 31;
    if (k >= K) return;
    float cs = 0;
    for (int b = lane; b < B; b += 32) {
        size_t p = (size_t)b * K + k; float o = O[p];
        if (Oprev) { float nv = Onew[p]; o += nv - Oprev[p]; O[p] = o; Oprev[p] = nv; Onew[p] = 0; }
        if (Onext) cs += fmaxf(o - Onext[p], 0.f);
    }
    if (Onext) {
        WSUM(cs)
        for (int b = lane; b < B; b += 32) {
            size_t p = (size_t)b * K + k;
            float o = fmaxf(O[p] - Onext[p], 0.f), e = Prb[b] * cs;
            L[p] = Th[b] * __logf((e + 1.f) / (o + e + 1.f));
        }
    }
    if (Oprev) {
        float q = 0;
        for (int j = lane; j < d; j += 32) {
            size_t p = (size_t)k * d + j; float nv = Ynew[p], v = Ysum[p] + nv - Yprev[p];
            Ysum[p] = v; Yprev[p] = nv; q += v * v;
        }
        WSUM(q)
        float inv = q > 0.f ? rsqrtf(q) : 0.f;  // (a zero centroid stays zero)
        for (int j = lane; j < d; j += 32) Y[(size_t)k * d + j] = Ysum[(size_t)k * d + j] * inv;
    }
}

// O = sum of per-block O, Ysum = sum of per-block Y, Y = normalised Ysum.
__global__ void k_reset(float* O, const float* Oblk, float* Ysum, const float* Yblk, float* Y,
                        int nblk, int B, int K, int d) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    for (int b = 0; b < B; b++) {
        float a = 0;
        for (int s = 0; s < nblk; s++) a += Oblk[((size_t)s * B + b) * K + k];
        O[(size_t)b * K + k] = a;
    }
    float q = 0;
    for (int j = 0; j < d; j++) {
        float a = 0;
        for (int s = 0; s < nblk; s++) a += Yblk[((size_t)s * K + k) * d + j];
        Ysum[(size_t)k * d + j] = a; q += a * a;
    }
    float inv = q > 0.f ? rsqrtf(q) : 0.f;
    for (int j = 0; j < d; j++) Y[(size_t)k * d + j] = Ysum[(size_t)k * d + j] * inv;
}

// After a first pass that visited only the first fb blocks: the others are taken
// to look like those (every block is a random sample of the cells), in
// proportion to their size.
__global__ void k_extrap(float* Oblk, float* Yblk, int nblk, int fb, int N, int bs, int B, int K, int d) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const float done = (float)min(N, fb * bs);
    for (int b = 0; b < B; b++) {
        float a = 0;
        for (int s = 0; s < fb; s++) a += Oblk[((size_t)s * B + b) * K + k];
        for (int s = fb; s < nblk; s++) Oblk[((size_t)s * B + b) * K + k] = a * (min(bs, N - s * bs) / done);
    }
    for (int j = 0; j < d; j++) {
        float a = 0;
        for (int s = 0; s < fb; s++) a += Yblk[((size_t)s * K + k) * d + j];
        for (int s = fb; s < nblk; s++) Yblk[((size_t)s * K + k) * d + j] = a * (min(bs, N - s * bs) / done);
    }
}

// Diversity term: sum_bk theta[b] O log((O+E+1)/(E+1)).
__global__ void k_div(const float* O, const float* Prb, const float* Th, double* out, int B, int K) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float cs = 0;
    for (int b = 0; b < B; b++) cs += O[(size_t)b * K + k];
    double a = 0;
    for (int b = 0; b < B; b++) {
        float o = O[(size_t)b * K + k], e = Prb[b] * cs;
        a += Th[b] * o * __logf((o + e + 1.f) / (e + 1.f));
    }
    atomicAdd(out, a);
}

__global__ void k_sum(const float* x, int n, double* out) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float v = t < n ? x[t] : 0.f;
    WSUM(v)
    if ((t & 31) == 0 && t < n) atomicAdd(out, (double)v);
}

// Ridge regression per cluster, one thread per (cluster k, PC j): W[b,k,j]
// holds (R_b^T P_b)[k,j] on entry and the batch-specific correction
// coefficient on exit (intercept removed).
__global__ void k_ridge(float* W, const float* O, const float* Prb, const float* Nb,
                        int B, int K, int d, float alpha) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= K * d) return;
    int k = t / d, j = t - k * d;
    float cs = 0, norm = 0, in = 0;
    for (int b = 0; b < B; b++) cs += O[(size_t)b * K + k];
    for (int b = 0; b < B; b++) {
        float o = O[(size_t)b * K + k];
        if (o >= 1e-5f * Nb[b]) {
            float lam = alpha * Prb[b] * cs, f = lam / (o + lam);
            norm += f * o; in += f * W[((size_t)b * K + k) * d + j];
        }
    }
    if (norm > 0.f) in /= norm;
    for (int b = 0; b < B; b++) {
        float o = O[(size_t)b * K + k];
        float* w = W + ((size_t)b * K + k) * d + j;
        *w = o >= 1e-5f * Nb[b] ? (*w - o * in) / (o + alpha * Prb[b] * cs) : 0.f;
    }
}

// ---- k-means
template <class T>
__global__ void k_assign(const T* S, const float* cn, int* lab, float* best, int n, int K, const int* batch) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
    if (batch[i] < 0) { if (lane == 0) { lab[i] = -1; best[i] = 0.f; } return; }  // a padding row
    const T* s = S + (size_t)i * K;
    float m = -3.0e38f; int a = 0;
    for (int j = lane; j < K; j += 32) { float v = tof(s[j]) - cn[j]; if (v > m) { m = v; a = j; } }
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_xor_sync(0xffffffffu, m, o); int a2 = __shfl_xor_sync(0xffffffffu, a, o);
        if (m2 > m || (m2 == m && a2 < a)) { m = m2; a = a2; }
    }
    if (lane == 0) { lab[i] = a; best[i] = m; }
}

template <class T>
__global__ void k_accum(const T* Z, const int* lab, float* Csum, float* cnt, int n, int d) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * d) return;
    int i = (int)(t / d), j = (int)(t - (long long)i * d);
    if (lab[i] < 0) return;
    atomicAdd(&Csum[(size_t)lab[i] * d + j], tof(Z[t]));
    if (j == 0) atomicAdd(&cnt[lab[i]], 1.f);
}

__global__ void k_cupd(float* Csum, float* cnt, float* C, float* cn, int K, int d) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float c = cnt[k];
    if (c > 0.f) {
        float inv = 1.f / c, q = 0;
        for (int j = 0; j < d; j++) { float v = Csum[(size_t)k * d + j] * inv; C[(size_t)k * d + j] = v; q += v * v; }
        cn[k] = 0.5f * q;
    }
    for (int j = 0; j < d; j++) Csum[(size_t)k * d + j] = 0;
    cnt[k] = 0;
}

// ---- cell orders
// key[i] = 32 random bits for cell i (sorting by them gives a random permutation)
// ---- e-means (Bessa et al. 2026, arXiv:2611.09501, Algorithm 1; see emeans()
// in core.cpp for the CPU version of the same): mini-batch k-means in which
// every centroid is a moving average of the cells assigned to it.

__device__ inline unsigned long long mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
// Pseudo-random permutation of [0, n): a 4-round Feistel network on 2 * half
// bits, re-applied until the result is below n. Evaluated per index, so a
// pass's random order of the rows needs no table.
__device__ inline unsigned long long permute(unsigned long long i, unsigned long long n, int half,
                                             unsigned long long key) {
    const unsigned long long mask = (1ull << half) - 1;
    while (true) {
        unsigned long long l = i >> half, r = i & mask;
        for (int rnd = 0; rnd < 4; rnd++) {
            unsigned long long x = l ^ (mix64(r + key + (unsigned long long)rnd * 0x9E3779B97F4A7C15ull) & mask);
            l = r; r = x;
        }
        i = (l << half) | r;
        if (i < n) return i;
    }
}

// The sample (the first n rows of Z) in a fresh random order: Xs[i] = Z[p(i)],
// flag[i] = lab[p(i)] (-1: a padding row). One warp per row.
template <class T>
__global__ void k_shuffle(const T* Z, const int* lab, T* Xs, int* flag, int n, int d, int half,
                          unsigned long long key) {
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(g >> 5), lane = (int)(g & 31);
    if (i >= n) return;
    const int r = (int)permute((unsigned long long)i, (unsigned long long)n, half, key);
    const T* src = Z + (size_t)r * d; T* dst = Xs + (size_t)i * d;
    for (int j = lane; j < d; j += 32) dst[j] = src[j];
    if (lane == 0) flag[i] = lab[r];
}

// A batch: every row to its nearest centroid (the largest x.c - |c|^2 / 2; S
// holds the x.c), and the row added to that centroid's sum and count. One warp
// per row. The sums are double: the rows arrive in no fixed order, and in float
// the last bits of a sum would depend on it; a centroid a hair's breadth
// different then tips an assignment or a revival, and two runs of e-means end
// 1% apart.
template <class T>
__global__ void k_nearest_add(const T* S, const float* cn, const T* X, const int* flag,
                              double* Csum, float* cnt, int n, int K, int d) {
    long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(g >> 5), lane = (int)(g & 31);
    if (i >= n || flag[i] < 0) return;
    const T* s = S + (size_t)i * K;
    float m = -3.0e38f; int a = 0;
    for (int j = lane; j < K; j += 32) { float v = tof(s[j]) - cn[j]; if (v > m) { m = v; a = j; } }
    for (int o = 16; o > 0; o >>= 1) {
        float m2 = __shfl_xor_sync(0xffffffffu, m, o); int a2 = __shfl_xor_sync(0xffffffffu, a, o);
        if (m2 > m || (m2 == m && a2 < a)) { m = m2; a = a2; }
    }
    const T* x = X + (size_t)i * d;
    for (int j = lane; j < d; j += 32) atomicAdd(&Csum[(size_t)a * d + j], (double)tof(x[j]));
    if (lane == 0) atomicAdd(&cnt[a], 1.f);
}

// |c|^2 / 2 and the float16 copy of every centroid, for the next batch.
__global__ void k_cnh(const float* C, float* cn, __half* Ch, int K, int d) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    float q = 0;
    for (int j = 0; j < d; j++) { float v = C[(size_t)k * d + j]; q += v * v; Ch[(size_t)k * d + j] = __float2half(v); }
    cn[k] = 0.5f * q;
}

// The moving averages take a step towards the batch means, one thread per
// centroid: N <- (1 - a) N + a n, c <- c + (a n / N)(sum / n - c). The batch's
// sums and counts are cleared; on the last pass they are also added to psum,
// pcnt. `finish`: also what k_cnh does (not when a revival follows).
__global__ void k_ema(float* C, float* usage, double* Csum, float* cnt, float* psum, float* pcnt,
                      float* cn, __half* Ch, int K, int d, float alpha, int last, int finish) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const float n = cnt[k];
    float u = usage[k] * (1.f - alpha);
    if (n > 0.f) {
        const float mass = u + alpha * n, w = alpha * n / mass, inv = 1.f / n;
        for (int j = 0; j < d; j++) {
            const size_t p = (size_t)k * d + j; const float sum = (float)Csum[p];
            C[p] += w * (sum * inv - C[p]);
            if (last) psum[p] += sum;
            Csum[p] = 0;
        }
        if (last) pcnt[k] += n;
        u = mass; cnt[k] = 0;
    }
    usage[k] = u;
    if (finish) {
        float q = 0;
        for (int j = 0; j < d; j++) { float v = C[(size_t)k * d + j]; q += v * v; Ch[(size_t)k * d + j] = __float2half(v); }
        cn[k] = 0.5f * q;
    }
}

// Revival: centroids whose mass is below a tenth of the mean are moved onto
// busy ones, drawn without replacement in proportion to their mass, which they
// split in two (the copies told apart in one coordinate, the mass halved). A
// single thread; `key` is scratch of K floats, left zeroed.
__global__ void k_revive(float* C, float* usage, float* key, int K, int d, unsigned long long state) {
    if (blockIdx.x || threadIdx.x) return;
    float total = 0;
    for (int k = 0; k < K; k++) total += usage[k];
    const float thr = 0.1f * total / K;
    for (int k = 0; k < K; k++) {
        if (usage[k] < thr) { key[k] = -3.0e38f; continue; }   // to be revived
        const float u = ((float)(mix64(state + (unsigned long long)k * 0x9E3779B97F4A7C15ull) >> 40) + 0.5f) / 16777216.f;
        key[k] = logf(usage[k]) - logf(-logf(u));
    }
    for (int k = 0; k < K; k++) {
        if (key[k] != -3.0e38f) continue;
        int q = -1; float best = -1.0e38f;
        for (int j = 0; j < K; j++) if (key[j] > best) { best = key[j]; q = j; }
        if (q < 0) break;                                       // no donor left
        key[q] = -2.0e38f;
        for (int j = 0; j < d; j++) C[(size_t)k * d + j] = C[(size_t)q * d + j];
        C[(size_t)k * d] = nextafterf(C[(size_t)q * d], 3.0e38f);
        usage[q] *= 0.5f; usage[k] = usage[q];
    }
    for (int k = 0; k < K; k++) key[k] = 0;
}

// At the end every centroid is the mean of the cells the last pass gave it.
__global__ void k_close(float* C, const float* psum, const float* pcnt, int K, int d) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K || !(pcnt[k] > 0.f)) return;
    for (int j = 0; j < d; j++) C[(size_t)k * d + j] = psum[(size_t)k * d + j] / pcnt[k];
}

__global__ void k_randkey(unsigned* key, int n, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long z = seed + 0x9E3779B97F4A7C15ull * (unsigned long long)(i + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    key[i] = (unsigned)((z ^ (z >> 31)) >> 32);
}
// key[p] = (block of position p, batch of the cell at p)
template <class T>
__global__ void k_blockkey(T* key, const int* ord, const int* batch, int n, int bs, int B) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n) key[p] = (T)(p / bs) * (T)B + (T)batch[ord[p]];
}
// dst[i] = src[idx[i]]
__global__ void k_take(int* dst, const int* src, const int* idx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[idx[i]];
}

// ---------------------------------------------------------------- host side

namespace {

struct Gpu {
    bool init = false;
    int dev = 0;
    cublasHandle_t h;
    cusolverDnHandle_t sol = nullptr;
    cudaStream_t s_up = nullptr, s_cmp = nullptr;  // PCA: uploads / compute run concurrently
    std::vector<cudaEvent_t> ev;
    std::vector<cudaEvent_t> sev;   // hg_run's staging slots: their last upload
    size_t capNd = 0, capRaw = 0, capN = 0, capRb = 0, capPc = 0, capTt = 0, capTiles = 0, capBT = 0,
           capCT = 0, capXs = 0, capRs = 0;  // capNd, capRb, capXs, capRs in bytes
    int h16 = 0;        // Z and R stored as __half
    int sms = 0;        // streaming multiprocessors of the device
    int smem = 0;       // shared memory a CUDA block may have (opting in)
    int fused = -1;     // whether k_dotsoftmax has tensor-core code for the device (-1: not known yet)
    __half* Yh = 0;     // half copy of the centroids for the half gemm
    __half* Wh = 0;     // ... and of the correction coefficients
    int d = 0, K = 0, B = 0, nblk = 0;
    // Rb: the soft assignments of one block; Pc: a chunk of tiles of the PCs;
    // Tt: that chunk's sums R^T P, a K x d matrix per tile
    float *raw = 0, *Z = 0, *Pc = 0, *Rb = 0, *Tt = 0, *okm = 0, *oen = 0, *O = 0, *Onew = 0,
          *Oblk = 0, *L = 0, *Prb = 0, *Nb = 0, *Th = 0, *Ysum = 0, *Ynew = 0, *Yblk = 0, *Yblk2 = 0, *Y = 0,
          *W = 0, *C = 0, *Csum = 0, *cnt = 0, *cn = 0,
          *Xs = 0, *Rs = 0, *usage = 0, *psum = 0, *pcnt = 0;   // e-means: the shuffled sample, a batch's
                                                                // dot products, masses, last-pass sums
    int *ord_blk = 0, *lab = 0, *klab = 0, *kidx = 0, *bad = 0, *counts = 0,
        *tfirst = 0, *tn = 0, *tbatch = 0;   // the tiles of all blocks, block after block
    // device arrays of pointers for the batched products: per tile, its batch's W
    // (float, half); per tile of a block, its rows of Rb; per tile of a chunk, of Pc
    void **pA = 0, **pAh = 0, **pB = 0, **pC = 0;
    double* acc = 0;
    double* Csd = 0;    // e-means: a batch's sums per centroid
    void* pinned = 0; size_t pinned_bytes = 0;
} G;

// The failed CUDA-library call behind a nonzero return, for hg_last_error; our own
// functions (CK(dalloc(...)) etc.) return line numbers and leave the inner message.
thread_local char g_err[512];
#if CUDART_VERSION >= 11050   // (cublasGetStatusString is new in CUDA 11.4.2)
#define CUBLAS_STRING(c) cublasGetStatusString((cublasStatus_t)(c))
#else
#define CUBLAS_STRING(c) "cuBLAS error"
#endif
void note_err(const char* expr, int code, int line) {
    const char* what = !strncmp(expr, "cublas", 6) ? CUBLAS_STRING(code)
                     : !strncmp(expr, "cusolver", 8) ? "cuSOLVER error"
                     : cudaGetErrorString((cudaError_t)code);
    snprintf(g_err, sizeof g_err, "%s failed with %d (%s) at line %d", expr, code, what, line);
}
// a CUDA runtime, cuBLAS or cuSOLVER call (not a local such as cuda_err)
bool lib_call(const char* e) {
    return (!strncmp(e, "cuda", 4) && e[4] >= 'A' && e[4] <= 'Z') || !strncmp(e, "cublas", 6) ||
           !strncmp(e, "cusolver", 8);
}
#define CK(x) do { int ck_ = (int)(x); if (ck_ != 0) { if (lib_call(#x)) note_err(#x, ck_, __LINE__); \
                                                return __LINE__; } } while (0)

template <class T> int dalloc(T*& p, size_t n) {
    if (p) cudaFree(p);
    p = 0;
    if (cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) == cudaSuccess) return 0;
    // Out of memory. Clear the error, which CUDA keeps as this thread's last
    // one: a later call checks the last error after launching its kernels
    // (build_orders) and would take it for its own.
    p = 0;
    note_err("cudaMalloc", (int)cudaGetLastError(), __LINE__);
    return 1;
}

int ensure_pinned(size_t need) {
    if (need > G.pinned_bytes) {
        if (G.pinned) cudaFreeHost(G.pinned);
        G.pinned = 0; G.pinned_bytes = 0;
        if (cudaHostAlloc(&G.pinned, need, cudaHostAllocDefault) != cudaSuccess) {
            G.pinned = 0; note_err("cudaHostAlloc", (int)cudaGetLastError(), __LINE__);  // (as in dalloc)
            return __LINE__;
        }
        G.pinned_bytes = need;
    }
    return 0;
}

void free_all();

// Select the device for the calling thread; buffers belong to one device at a time.
int use_device(int dev) {
    g_err[0] = 0;
    if (G.init && dev != G.dev) {
        CK(cudaSetDevice(G.dev));
        free_all();
        cublasDestroy(G.h);
        if (G.sol) { cusolverDnDestroy(G.sol); G.sol = nullptr; }
        if (G.s_up) { cudaStreamDestroy(G.s_up); cudaStreamDestroy(G.s_cmp); G.s_up = G.s_cmp = nullptr; }
        for (auto e : G.ev) cudaEventDestroy(e);
        G.ev.clear();
        for (auto e : G.sev) cudaEventDestroy(e);
        G.sev.clear();
        G.init = false;
    }
    CK(cudaSetDevice(dev));
    if (!G.init) {
        CK(cublasCreate(&G.h)); G.init = true; G.dev = dev; G.fused = -1;
        CK(cudaDeviceGetAttribute(&G.sms, cudaDevAttrMultiProcessorCount, dev));
        CK(cudaDeviceGetAttribute(&G.smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    }
    return 0;
}

// Whether `dev`'s primary context is active, from the driver library the runtime
// has loaded (not linked: the library loads without a driver).
bool primary_active(int dev) {
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) return false;
    auto get = (int (*)(int*, int))dlsym(lib, "cuDeviceGet");
    auto state = (int (*)(int, unsigned*, int*))dlsym(lib, "cuDevicePrimaryCtxGetState");
    int cu = 0, active = 0; unsigned flags = 0;
    const bool ok = get && state && !get(&cu, dev) && !state(cu, &flags, &active) && active;
    dlclose(lib);
    return ok;
}

// Every entry point puts the calling thread's current device back on return:
// CuPy and PyTorch take it for the device of their next operations. Not if
// that device's primary context is inactive, though: since CUDA 12
// cudaSetDevice makes one, which takes memory on a GPU the caller never used.
struct DeviceGuard {
    int prev = -1;
    DeviceGuard() { if (cudaGetDevice(&prev) != cudaSuccess) { cudaGetLastError(); prev = -1; } }
    ~DeviceGuard() {
        int cur = -1;
        if (prev < 0 || cudaGetDevice(&cur) != cudaSuccess || cur == prev || !primary_active(prev)) return;
        if (cudaSetDevice(prev) != cudaSuccess) cudaGetLastError();
    }
};

// hg_run's host input and output go through pinned memory in slots of
// STAGE_BYTES, two for each of at most STAGE_THREADS staging threads: a thread
// fills one slot while the transfer from its other one runs. (Staging the whole
// array took N * d * 4 bytes of pinned memory: 1.9 GB for 10 million cells and
// 50 PCs.)
const size_t STAGE_BYTES = (size_t)4 << 20;
const int STAGE_THREADS = 8;

// Rows per chunk of tiles in the per-batch products, unless the caller asks
// for another number; and the most the sums of a chunk may take.
const long long CHUNK_ROWS = 1 << 18;
const size_t TT_BYTES = (size_t)96 << 20;
// cells per cluster that the first, penalty-free assignment pass looks at (as on the CPU)
const int FIRST_PASS_CELLS = 300;
// e-means: the batch is this many times the paper's batch law (the initial
// step still comes from its step law, for that batch). The law was fitted for
// large inputs; on a sample of 50-100,000 cells it gives about 80 steps of
// 1-2 thousand rows, each of which costs a fixed 30 us of kernel launches
// here (and about 100 us of thread start-up on the CPU). With 4 times the
// batch, 20 steps still end 1.1-1.3% below the loss of Lloyd's algorithm
// stopped at its tolerance (the law's batch: 1.5-2.0%; 8 times: 0.3-0.5%).
const double EMEANS_BATCH = 4;

// Np: rows of the block order with its padding (an upper bound); rb: rows of
// the largest block (likewise). host_io: whether an (N x d) float array is
// staged through pinned memory (not when both the input and the output live on
// the device). need_raw: whether an (N x d) float device buffer is needed for
// the uploaded PCs and / or the result on its way to the host. h16: store Z
// and R as half precision.
int ensure(long long N, long long Np, long long rb, int d, int K, int B, int nblk, int host_io, int need_raw,
           int h16) {
    // big buffers only grow; small ones are rebuilt when the shape changes
    const size_t es = h16 ? sizeof(__half) : sizeof(float);
    G.h16 = h16;
    if ((size_t)Np * d * es > G.capNd) { G.capNd = 0; CK(dalloc(G.Z, ((size_t)Np * d * es + 3) / 4)); G.capNd = (size_t)Np * d * es; }
    if (need_raw && (size_t)N * d > G.capRaw) { G.capRaw = 0; CK(dalloc(G.raw, N * d)); G.capRaw = (size_t)N * d; }
    if ((size_t)Np > G.capN) {
        G.capN = 0;
        CK(dalloc(G.okm, Np)); CK(dalloc(G.oen, Np)); CK(dalloc(G.ord_blk, Np)); CK(dalloc(G.lab, Np));
        CK(dalloc(G.klab, Np)); G.capN = Np;
    }
    if ((size_t)rb * K * es > G.capRb) { G.capRb = 0; CK(dalloc(G.Rb, ((size_t)rb * K * es + 3) / 4)); G.capRb = (size_t)rb * K * es; }
    if (!G.bad || !G.acc) { CK(dalloc(G.bad, 1)); CK(dalloc(G.acc, 4)); }
    if (d != G.d || K != G.K || B != G.B || nblk != G.nblk) {
        G.d = -1;  // (until all of them are there: a failure below leaves the shape unknown)
        size_t BK = (size_t)B * K, Kd = (size_t)K * d;
        CK(dalloc(G.O, BK)); CK(dalloc(G.Onew, BK)); CK(dalloc(G.Oblk, BK * nblk)); CK(dalloc(G.L, BK));
        CK(dalloc(G.Prb, B)); CK(dalloc(G.Nb, B)); CK(dalloc(G.Th, B)); CK(dalloc(G.Ysum, Kd)); CK(dalloc(G.Ynew, Kd));
        CK(dalloc(G.Yblk, Kd * nblk)); CK(dalloc(G.Yblk2, Kd * nblk)); CK(dalloc(G.Y, Kd)); CK(dalloc(G.W, BK * d));
        CK(dalloc(G.C, Kd)); CK(dalloc(G.Csum, Kd)); CK(dalloc(G.cnt, K));
        CK(dalloc(G.cn, K)); CK(dalloc(G.kidx, K)); CK(dalloc(G.Yh, Kd)); CK(dalloc(G.Wh, BK * d));
        CK(dalloc(G.usage, K)); CK(dalloc(G.psum, Kd)); CK(dalloc(G.pcnt, K)); CK(dalloc(G.Csd, Kd));
        CK(dalloc(G.counts, (size_t)nblk * B));
    }
    G.d = d; G.K = K; G.B = B; G.nblk = nblk;
    return ensure_pinned(host_io ? 2 * STAGE_THREADS * STAGE_BYTES : 0);
}

// The tile tables (ntiles tiles in all, at most BT in a block) and the scratch
// for chunks of at most CT tiles of t rows.
int ensure_tiles(size_t ntiles, size_t BT, size_t CT, int t, int d, int K) {
    if (ntiles > G.capTiles) {
        G.capTiles = 0;
        CK(dalloc(G.tfirst, ntiles)); CK(dalloc(G.tn, ntiles)); CK(dalloc(G.tbatch, ntiles));
        CK(dalloc(G.pA, ntiles)); CK(dalloc(G.pAh, ntiles));
        G.capTiles = ntiles;
    }
    if (BT > G.capBT) { G.capBT = 0; CK(dalloc(G.pB, BT)); G.capBT = BT; }
    if (CT * t * d > G.capPc) { G.capPc = 0; CK(dalloc(G.Pc, CT * t * d)); G.capPc = CT * t * d; }
    if (CT * K * d > G.capTt) { G.capTt = 0; CK(dalloc(G.Tt, CT * K * d)); G.capTt = CT * K * d; }
    if (CT > G.capCT) { G.capCT = 0; CK(dalloc(G.pC, CT)); G.capCT = CT; }
    return 0;
}

// Rows per tile. The padding is about B * t / 2 rows a block; it costs work in
// proportion, but small tiles cost more in the per-batch products (a K x d
// matrix of sums per tile), so t only shrinks when a quarter of the rows would
// be padding.
int tile_rows(int B, int bs) {
    int t = 128;
    while (t > 16 && (double)B * t / 2 > 0.25 * bs) t /= 2;
    return t;
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31); }
    uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
};

// Build the block order on the GPU, still without its padding (see "Layout" at
// the top): a random permutation of the cells cut into blocks of bs cells, each
// block sorted by batch. ord_out[p] = the cell at position p, lab_out[p] = its
// batch; key and dbatch are scratch (N ints each; key may not be ord_out).
// `batch` is validated and counted on the CPU. Returns 1 / 2 for a batch code
// out of range / an empty batch, -1 for a CUDA failure.
int build_orders(const int32_t* batch, int N, int B, int bs, int nblk, uint64_t seed,
                 std::vector<float>& Nb, int* ord_out, int* lab_out, int* key_buf, int* dbatch) {
    std::vector<int> count(B, 0);
    Nb.resize(B);
    for (int i = 0; i < N; i++) {
        if ((uint32_t)batch[i] >= (uint32_t)B) return 1;
        count[batch[i]]++;
    }
    for (int b = 0; b < B; b++) { if (count[b] == 0) return 2; Nb[b] = (float)count[b]; }
    cudaGetLastError();  // (an earlier error of this thread's, not ours: see the check at the end)
    try {
        const dim3 g((N + 255) / 256);
        thrust::device_ptr<int> ord(ord_out), key(key_buf);
        thrust::device_ptr<unsigned> ukey((unsigned*)key_buf);
        if (cudaMemcpy(dbatch, batch, (size_t)N * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        k_randkey<<<g, 256>>>((unsigned*)key_buf, N, seed * 0x2545F4914F6CDD1Dull + 0x1234567ull);
        thrust::sequence(thrust::device, ord, ord + N);
        thrust::sort_by_key(thrust::device, ukey, ukey + N, ord);
        if ((long long)nblk * B < (1LL << 31)) {
            k_blockkey<int><<<g, 256>>>(key_buf, ord_out, dbatch, N, bs, B);
            thrust::stable_sort_by_key(thrust::device, key, key + N, ord);
        } else {  // many tiny blocks x many batches: 64-bit keys
            long long* k64 = nullptr;
            if (cudaMalloc(&k64, (size_t)N * sizeof(long long)) != cudaSuccess) return -1;
            k_blockkey<long long><<<g, 256>>>(k64, ord_out, dbatch, N, bs, B);
            thrust::device_ptr<long long> kp(k64);
            thrust::stable_sort_by_key(thrust::device, kp, kp + N, ord);
            cudaFree(k64);
        }
        k_take<<<g, 256>>>(lab_out, dbatch, ord_out, N);
    } catch (...) { return -1; }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

#ifdef __F16C__
void f32_to_f16(const float* s, uint16_t* o, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i*)(o + i), _mm256_cvtps_ph(_mm256_loadu_ps(s + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    for (; i < n; i++) o[i] = _cvtss_sh(s[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
// o = p - float(h)
void sub_f16(const float* p, const uint16_t* h, float* o, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(o + i, _mm256_sub_ps(_mm256_loadu_ps(p + i), _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(h + i)))));
    for (; i < n; i++) o[i] = p[i] - _cvtsh_ss(h[i]);
}
const bool HAVE_F16 = true;
#else
void f32_to_f16(const float*, uint16_t*, size_t) {}
void sub_f16(const float*, const uint16_t*, float*, size_t) {}
const bool HAVE_F16 = false;
#endif

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline dim3 wgrid(long long n) { return dim3((unsigned)((n * 32 + 255) / 256)); }  // warp per row, 256 threads
// k_softmax: 8 warps per CUDA block, 4 cells per warp. On a block of hypomap's
// (38438 cells, K = 100, half) it takes 30 us; reading and writing R once takes
// 22 us. (One warp per cell with the column sums in shared memory: 79 us.)
const int SOFTMAX_THREADS = 256, SOFTMAX_CPW = 4;
// k_softmax_wide: SOFTMAX_THREADS / 32 cells per block. With 8 cells the kernel is 30%
// faster than with 32 (2.5 -> 1.7 ms per million cells; 4 cells: 2.3 ms): fewer
// warps contend for the block's column sums in shared memory.
inline dim3 sgrid(long long n) { return dim3((unsigned)((n * 32 + SOFTMAX_THREADS - 1) / SOFTMAX_THREADS)); }
inline dim3 tgrid(long long n) { return dim3((unsigned)((n + 127) / 128)); }       // thread per item, 128 threads

const float ONE = 1.f, ZERO = 0.f, NEG1 = -1.f;
// Zb, D / Rb, Xb below are float or __half arrays according to G.h16. The half
// products use the tensor cores; they accumulate in float.
// D (n x K) = Zb (n x d) Y^T
inline int gemm_dot(const void* Zb, int n, const float* Y, void* D) {
    if (!G.h16)
        return cublasSgemm(G.h, CUBLAS_OP_T, CUBLAS_OP_N, G.K, n, G.d, &ONE, Y, G.d, (const float*)Zb, G.d,
                           &ZERO, (float*)D, G.K);
    k_tohalf<<<tgrid((long long)G.K * G.d), 128>>>(Y, G.Yh, G.K * G.d);
    return cublasGemmEx(G.h, CUBLAS_OP_T, CUBLAS_OP_N, G.K, n, G.d, &ONE, G.Yh, CUDA_R_16F, G.d, Zb, CUDA_R_16F,
                        G.d, &ZERO, D, CUDA_R_16F, G.K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
// out (K x d, float) = Rb^T Xb
inline int gemm_rtx(const void* Rb, const void* Xb, int n, float* out) {
    if (!G.h16)
        return cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_T, G.d, G.K, n, &ONE, (const float*)Xb, G.d,
                           (const float*)Rb, G.K, &ZERO, out, G.d);
    return cublasGemmEx(G.h, CUBLAS_OP_N, CUBLAS_OP_T, G.d, G.K, n, &ONE, Xb, CUDA_R_16F, G.d, Rb, CUDA_R_16F,
                        G.K, &ZERO, out, CUDA_R_32F, G.d, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
// row-copy launchers for the four (source, destination) element types
template <class S, class D>
inline void rows(const S* src, const int* si, D* dst, const int* di, int n, int w, int normalize) {
    if (w % 2 == 0 && (uintptr_t)src % (2 * sizeof(S)) == 0 && (uintptr_t)dst % (2 * sizeof(D)) == 0)
        k_rows<S, D, true><<<wgrid(n), 256>>>(src, si, dst, di, n, w, normalize, G.bad);
    else
        k_rows<S, D, false><<<wgrid(n), 256>>>(src, si, dst, di, n, w, normalize, G.bad);
}
template <class S>
inline void rows_to(int h16, const S* src, const int* si, void* dst, const int* di, int n, int w, int normalize) {
    if (h16) rows(src, si, (__half*)dst, di, n, w, normalize);
    else rows(src, si, (float*)dst, di, n, w, normalize);
}
template <class D>
inline void rows_from(int h16, const void* src, const int* si, D* dst, const int* di, int n, int w, int normalize) {
    if (h16) rows((const __half*)src, si, dst, di, n, w, normalize);
    else rows((const float*)src, si, dst, di, n, w, normalize);
}
inline void softmax(void* R, const float* L, const int* lab, float* okm, float* oen, float* O, int n, int K,
                    int B, int bs, float c, int useL, int want) {
    if (K > 128) {
        if (G.h16) k_softmax_wide<__half><<<sgrid(n), SOFTMAX_THREADS, K * sizeof(float)>>>((__half*)R, L, lab, okm, oen, O, n, K, B, bs, c, useL, want);
        else k_softmax_wide<float><<<sgrid(n), SOFTMAX_THREADS, K * sizeof(float)>>>((float*)R, L, lab, okm, oen, O, n, K, B, bs, c, useL, want);
        return;
    }
    const int W = SOFTMAX_THREADS / 32, cells = W * SOFTMAX_CPW;
    const dim3 g((unsigned)((n + cells - 1) / cells));
    const size_t shm = (size_t)W * (K * sizeof(float) + sizeof(int));
#define SOFTMAX_ARGS L, lab, okm, oen, O, n, K, B, bs, c, useL, want
    if (G.h16 && K % 4 == 0) k_softmax<__half, true, SOFTMAX_CPW><<<g, SOFTMAX_THREADS, shm>>>((__half*)R, SOFTMAX_ARGS);
    else if (G.h16) k_softmax<__half, false, SOFTMAX_CPW><<<g, SOFTMAX_THREADS, shm>>>((__half*)R, SOFTMAX_ARGS);
    else if (K % 4 == 0) k_softmax<float, true, SOFTMAX_CPW><<<g, SOFTMAX_THREADS, shm>>>((float*)R, SOFTMAX_ARGS);
    else k_softmax<float, false, SOFTMAX_CPW><<<g, SOFTMAX_THREADS, shm>>>((float*)R, SOFTMAX_ARGS);
#undef SOFTMAX_ARGS
}

// k_dotsoftmax: whether it can run here (the code the device runs was compiled
// for 7.5 or later: not the PTX for 6.0) and for this shape; its launch: as
// many CUDA blocks as fit on the device at once (fewer for a small block of
// cells), each taking a run of the tiles. Blocks of 16 warps, or of 8 where
// the shared memory of 16 is more than a block may have (d and K near 128).
const int FUSED_DMAX = 128;
inline size_t fused_smem(int d, int K, int W) {
    const int NT = (K + 7) / 8, dw = 8 * ((d + 15) / 16) + 4, tw = (std::max(16 * dw, 8 * K) + 3) & ~3;
    return sizeof(unsigned) * ((size_t)8 * NT * dw + (size_t)W * tw + (size_t)W * K + W);
}
inline bool fused_ok(int d, int K) {
    if (G.fused < 0) {
        cudaFuncAttributes a;
        G.fused = cudaFuncGetAttributes(&a, k_dotsoftmax<1>) == cudaSuccess && a.ptxVersion >= 75;
    }
    return G.fused && G.h16 && K <= 128 && d <= FUSED_DMAX && fused_smem(d, K, 8) <= (size_t)G.smem;
}
template <int NT>
int fused_launch(const __half* Z, const float* Y, __half* R, const float* L, const int* lab, float* okm, float* oen,
                 float* O, int n, int d, int K, int B, int bs, float c, int useL, int want) {
    static int cd = -1, cK = -1, cdev = -1, W = 0, per = 0;   // for the last shape: warps, blocks per multiprocessor
    if (d != cd || K != cK || G.dev != cdev) {
        W = fused_smem(d, K, 16) <= (size_t)G.smem ? 16 : 8;
        const size_t shm = fused_smem(d, K, W);
        if (shm > 48 * 1024)
            CK(cudaFuncSetAttribute(k_dotsoftmax<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_dotsoftmax<NT>, 32 * W, shm));
        if (per < 1) return __LINE__;
        cd = d; cK = K; cdev = G.dev;
    }
    const int tiles = (n + 15) / 16, grid = std::max(1, std::min(per * G.sms, (tiles + W - 1) / W));
    k_dotsoftmax<NT><<<grid, 32 * W, fused_smem(d, K, W)>>>(Z, Y, R, L, lab, okm, oen, O, n, d, K, B, bs, c, useL, want);
    return 0;
}
// R (n x K, half) = the soft assignments from the dot products of Zb's rows and Y
inline int dotsoftmax(const void* Zb, const float* Y, void* R, const float* L, const int* lab, float* okm,
                      float* oen, float* O, int n, int d, int K, int B, int bs, float c, int useL, int want) {
#define FUSED_CASE(nt) case nt: return fused_launch<nt>((const __half*)Zb, Y, (__half*)R, L, lab, okm, oen, O, \
                                                        n, d, K, B, bs, c, useL, want);
    switch ((K + 7) / 8) {
        FUSED_CASE(1) FUSED_CASE(2) FUSED_CASE(3) FUSED_CASE(4) FUSED_CASE(5) FUSED_CASE(6) FUSED_CASE(7)
        FUSED_CASE(8) FUSED_CASE(9) FUSED_CASE(10) FUSED_CASE(11) FUSED_CASE(12) FUSED_CASE(13) FUSED_CASE(14)
        FUSED_CASE(15) FUSED_CASE(16)
    }
#undef FUSED_CASE
    return __LINE__;
}
// The soft assignments of a block of cells (n rows of Z from Zb), R = softmax(c
// (Z Y^T - 1) + L[batch]) with the column sums into O: in one kernel where it
// can (fused_ok), else the product (cuBLAS) and then the softmax.
inline int assign(const void* Zb, const float* Y, const float* L, const int* lab, float* okm, float* oen, float* O,
                  int n, float c, int useL) {
    if (fused_ok(G.d, G.K)) return dotsoftmax(Zb, Y, G.Rb, L, lab, okm, oen, O, n, G.d, G.K, G.B, n, c, useL, 1);
    CK(gemm_dot(Zb, n, Y, G.Rb));
    softmax(G.Rb, L, lab, okm, oen, O, n, G.K, G.B, n, c, useL, 1);
    return 0;
}

// 1 if half-precision storage is usable on the current device: tensor cores
// (compute capability >= 7.0) and a cuBLAS that accepts the two products.
// -1 if the probe itself fails (no memory for it, a broken context): that says
// nothing about the device, so the caller must not remember the answer.
int half_ok() {
    cudaDeviceProp pr; int dev = 0;
    if (int e = cudaGetDevice(&dev)) { note_err("cudaGetDevice", e, __LINE__); return -1; }
    if (int e = cudaGetDeviceProperties(&pr, dev)) { note_err("cudaGetDeviceProperties", e, __LINE__); return -1; }
    if (pr.major < 7) return 0;
    __half* a = nullptr; float* o = nullptr;
    int e = cudaMalloc(&a, 64 * sizeof(__half));
    if (!e) e = cudaMalloc(&o, 16 * sizeof(float));
    if (e) {
        note_err("cudaMalloc", e, __LINE__);
        cudaFree(a); cudaGetLastError();   // (the error as in dalloc)
        return -1;
    }
    cudaMemset(a, 0, 64 * sizeof(__half));
    cublasStatus_t st = cublasGemmEx(G.h, CUBLAS_OP_T, CUBLAS_OP_N, 4, 4, 4, &ONE, a, CUDA_R_16F, 4, a + 16, CUDA_R_16F, 4,
                                     &ZERO, a + 32, CUDA_R_16F, 4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st == CUBLAS_STATUS_SUCCESS)
        st = cublasGemmEx(G.h, CUBLAS_OP_N, CUBLAS_OP_T, 4, 4, 4, &ONE, a, CUDA_R_16F, 4, a + 16, CUDA_R_16F, 4, &ZERO,
                          o, CUDA_R_32F, 4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    e = cudaDeviceSynchronize();
    cudaFree(a); cudaFree(o);
    if (e) { note_err("cudaDeviceSynchronize", e, __LINE__); return -1; }
    if (st == CUBLAS_STATUS_ALLOC_FAILED) { note_err("cublasGemmEx", st, __LINE__); return -1; }
    return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

// ---------------------------------------------------------------- PCA
//
// hg_pca(): PCA of a sparse cells x genes matrix (CSR, e.g. log-normalised
// counts of the highly variable genes), every gene scaled to zero mean and
// unit variance, optionally clipped to [-max_value, max_value] after scaling
// (as scanpy's `sc.pp.scale(max_value=10)` does).
//
// Exact covariance method, chunked over cells: each chunk of rows is expanded
// to a dense scaled matrix on the GPU and added to the genes x genes Gram
// matrix (cuBLAS syrk); the top eigenvectors come from cuSOLVER syevd; a
// second sweep over the chunks projects the cells. Device memory is
// O(nnz + chunk * genes + genes^2), never cells x genes.

// dense[i, g] = base[g]
__global__ void p_fill(float* dense, const float* base, long long total, int Gn) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < total) dense[t] = base[t % Gn];
}

// One warp per row: dense[i, g] = clip(x * a[g] + b[g]) for the row's non-zeros.
__global__ void p_scatter(const float* data, const int* idx, const long long* rowptr, long long off0,
                          const float* a, const float* b, float* dense, int n, int Gn, float maxv) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
    long long e = rowptr[i + 1] - off0;
    float* o = dense + (size_t)i * Gn;
    for (long long p = rowptr[i] - off0 + lane; p < e; p += 32) {
        int g = idx[p];
        o[g] = fmaxf(-maxv, fminf(data[p] * a[g] + b[g], maxv));
    }
}

// out[i, j] = -off[j]
__global__ void p_fillrows(float* out, const float* off, long long total, int d) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < total) out[t] = -off[t % d];
}

namespace {

struct PcaBuf {
    size_t cap_nnz = 0, cap_dense = 0, cap_rows = 0, cap_out = 0, cap_ones = 0;
    int Gn = 0, d = 0, lwork = 0;
    float *data = 0, *dense = 0, *a = 0, *b = 0, *base = 0, *C = 0, *colsum = 0, *ones = 0, *W = 0,
          *V = 0, *off = 0, *out = 0, *work = 0;
    int *idx = 0, *info = 0;
    long long* rowptr = 0;
} P;

void free_all() {
    float** fs[] = {&G.raw, &G.Z, &G.Pc, &G.Rb, &G.Tt, &G.Xs, &G.Rs, &G.usage, &G.psum, &G.pcnt, &G.okm, &G.oen, &G.O, &G.Onew, &G.Oblk, &G.L,
                    &G.Prb, &G.Nb, &G.Th, &G.Ysum, &G.Ynew, &G.Yblk, &G.Yblk2, &G.Y, &G.W, &G.C, &G.Csum, &G.cnt, &G.cn,
                    &P.data, &P.dense, &P.a, &P.b, &P.base, &P.C, &P.colsum, &P.ones, &P.W, &P.V,
                    &P.off, &P.out, &P.work};
    for (auto f : fs) { if (*f) cudaFree(*f); *f = 0; }
    int** is[] = {&G.ord_blk, &G.lab, &G.klab, &G.kidx, &G.bad, &G.counts, &G.tfirst, &G.tn, &G.tbatch,
                  &P.idx, &P.info};
    for (auto f : is) { if (*f) cudaFree(*f); *f = 0; }
    if (G.acc) cudaFree(G.acc);
    G.acc = 0;
    if (G.Csd) cudaFree(G.Csd);
    G.Csd = 0;
    if (G.Yh) cudaFree(G.Yh);
    G.Yh = 0;
    if (G.Wh) cudaFree(G.Wh);
    G.Wh = 0;
    void*** ps[] = {&G.pA, &G.pAh, &G.pB, &G.pC};
    for (auto f : ps) { if (*f) cudaFree(*f); *f = 0; }
    if (P.rowptr) cudaFree(P.rowptr);
    P.rowptr = 0;
    if (G.pinned) cudaFreeHost(G.pinned);
    G.pinned = 0; G.pinned_bytes = 0;
    G.capNd = G.capRaw = G.capN = G.capRb = G.capPc = G.capTt = G.capTiles = G.capBT = G.capCT = 0;
    G.capXs = G.capRs = 0;
    G.d = G.K = G.B = G.nblk = 0;
    P = PcaBuf();
}

int pca_ensure(long long nnz, long long N, int Gn, int d, int nc, int host_out) {
    if (!G.sol) CK(cusolverDnCreate(&G.sol));
    if (!G.s_up) { CK(cudaStreamCreate(&G.s_up)); CK(cudaStreamCreate(&G.s_cmp)); }
    if ((size_t)nnz > P.cap_nnz) { P.cap_nnz = 0; CK(dalloc(P.data, nnz)); CK(dalloc(P.idx, nnz)); P.cap_nnz = nnz; }
    if ((size_t)N + 1 > P.cap_rows) { P.cap_rows = 0; CK(dalloc(P.rowptr, N + 1)); P.cap_rows = N + 1; }
    if ((size_t)nc * Gn > P.cap_dense) { P.cap_dense = 0; CK(dalloc(P.dense, (size_t)nc * Gn)); P.cap_dense = (size_t)nc * Gn; }
    if ((size_t)nc > P.cap_ones) {
        P.cap_ones = 0;
        CK(dalloc(P.ones, nc));
        std::vector<float> o(nc, 1.f);
        CK(cudaMemcpy(P.ones, o.data(), nc * sizeof(float), cudaMemcpyHostToDevice));
        P.cap_ones = nc;   // (only now: a retry after a failed copy must fill it again)
    }
    if (host_out && (size_t)N * d > P.cap_out) { P.cap_out = 0; CK(dalloc(P.out, (size_t)N * d)); P.cap_out = (size_t)N * d; }
    if (Gn != P.Gn) {
        P.Gn = -1;  // (a failure below leaves the shape unknown)
        CK(dalloc(P.a, Gn)); CK(dalloc(P.b, Gn)); CK(dalloc(P.base, Gn)); CK(dalloc(P.colsum, Gn));
        CK(dalloc(P.W, Gn)); CK(dalloc(P.C, (size_t)Gn * Gn)); CK(dalloc(P.info, 1));
        CK(cusolverDnSsyevd_bufferSize(G.sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, Gn, P.C, Gn, P.W, &P.lwork));
        CK(dalloc(P.work, P.lwork));
    }
    if (Gn != P.Gn || d != P.d) { P.d = -1; CK(dalloc(P.V, (size_t)Gn * d)); CK(dalloc(P.off, d)); }
    P.Gn = Gn; P.d = d;
    return ensure_pinned(std::max((size_t)nnz * 8, host_out ? (size_t)N * d * sizeof(float) : 0));
}

}  // namespace

extern "C" const char* hg_last_error() { return g_err; }
extern "C" void hg_free() { DeviceGuard dg; if (G.init) { cudaSetDevice(G.dev); free_all(); } }

// Creates the CUDA context and library handles on `device` (the slow one-off
// part of the first call) and, if N > 0, allocates the buffers hg_run() needs
// for N cells x d PCs with host input/output.
extern "C" int hg_warmup(int device, long long N, int d, int K, int B, int nblk, int pca, int h16) {
    DeviceGuard dg;
    CK(use_device(device));
    if (pca && !G.sol) CK(cusolverDnCreate(&G.sol));
    if (N > 0) {
        const int bs = (int)((N + nblk - 1) / nblk), t = tile_rows(B, bs);
        const long long tiles = N / t + (long long)nblk * B, bt = bs / t + B;
        CK(ensure(N, tiles * t, bt * t, d, K, B, nblk, 1, 1, h16));
        CK(ensure_tiles((size_t)tiles, (size_t)bt, (size_t)std::min<long long>(bt, CHUNK_ROWS / t), t, d, K));
    }
    return 0;
}

// 1 / 0: whether `device` can store Z and R in half precision; negative on error.
extern "C" int hg_half_supported(int device) {
    DeviceGuard dg;
    if (use_device(device)) return -1;
    return half_ok();
}

// Returns 0 on success; negative = invalid input (-1 column index out of range,
// -2 rows not sorted / duplicate entries, -3 non-finite values, -4 eigensolver
// failed); positive = source line of a failed CUDA call.
// out: (N x d) scores, host memory or (out_dev) device memory.
// components (optional): (d x Gn) loadings; variance (optional): d explained
// variances; total_var: sum of all Gn variances (after scaling and clipping).
// timings: [statistics + staging, Gram matrix, eigendecomposition, projection (+ download)]
// mean, std (optional): Gn values, the scaling applied, (x - mean) / std (std 1 for a constant gene).
extern "C" int hg_pca(const float* data, const int32_t* indices, const int64_t* indptr, long long N_,
                      int Gn, int d, float max_value, long long chunk_rows, int nthreads, int device,
                      int out_dev, int profile, float* out, float* components, float* variance,
                      double* total_var, double* timings, double* mean, double* std_out) {
    DeviceGuard dg;
    const int N = (int)N_;
    const long long nnz = indptr[N];
    double t0 = now();
    CK(use_device(device));
    const int nc = (int)std::max<long long>(1, std::min<long long>(N, chunk_rows > 0 ? chunk_rows : std::max(256, (1 << 25) / Gn)));
    const int nch = (N + nc - 1) / nc;
    CK(pca_ensure(nnz, N, Gn, d, nc, !out_dev));
    while ((int)G.ev.size() < nch) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); G.ev.push_back(e); }
    auto tick = [&](int slot) { if (profile) { cudaDeviceSynchronize(); double t = now(); timings[slot] = t - t0; t0 = t; } };
    const float maxv = max_value > 0 ? max_value : 3.0e38f;
    float* dst = out_dev ? out : P.out;

    CK(cudaMemcpy(P.rowptr, indptr, ((size_t)N + 1) * sizeof(long long), cudaMemcpyHostToDevice));
    CK(cudaMemsetAsync(P.C, 0, (size_t)Gn * Gn * sizeof(float), G.s_cmp));
    CK(cudaMemsetAsync(P.colsum, 0, Gn * sizeof(float), G.s_cmp));

    // Three things at once: worker threads (a) copy the CSR arrays into pinned
    // memory and start their upload (stream s_up), (b) accumulate per-gene sums
    // and sums of squares; as soon as (b) is done one thread turns them into
    // the scaling and queues the Gram-matrix work (stream s_cmp) for every
    // chunk, each waiting only for that chunk's upload.
    float* st_data = (float*)G.pinned; int* st_idx = (int*)(st_data + nnz);
    std::vector<std::atomic<char>> staged(nch);
    for (auto& f : staged) f.store(0);
    std::atomic<int> next_stage(0), next_stat(0), stats_done(0), claimed(0), err(0), cuda_err(0);
    std::vector<double> sum(Gn, 0.0), sq(Gn, 0.0);
    std::mutex red;
    auto queue_chunk = [&](int c, bool gram) -> int {
        int r0 = c * nc, n = std::min(nc, N - r0);
        long long off0 = indptr[r0];
        cudaStream_t st = gram ? G.s_cmp : 0;
        if (gram) CK(cudaStreamWaitEvent(st, G.ev[c], 0));
        p_fill<<<dim3((unsigned)(((long long)n * Gn + 255) / 256)), 256, 0, st>>>(P.dense, P.base, (long long)n * Gn, Gn);
        p_scatter<<<wgrid(n), 256, 0, st>>>(P.data + off0, P.idx + off0, P.rowptr + r0, off0, P.a, P.b, P.dense, n, Gn, maxv);
        if (gram) {
            CK(cublasSgemv(G.h, CUBLAS_OP_N, Gn, n, &ONE, P.dense, Gn, P.ones, 1, &ONE, P.colsum, 1));
            CK(cublasSsyrk(G.h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, Gn, n, &ONE, P.dense, Gn, &ONE, P.C, Gn));
        } else {
            float* o = dst + (size_t)r0 * d;
            p_fillrows<<<dim3((unsigned)(((long long)n * d + 255) / 256)), 256>>>(o, P.off, (long long)n * d, d);
            CK(cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_N, d, n, Gn, &ONE, P.V, d, P.dense, Gn, &ONE, o, d));
        }
        return 0;
    };
    #pragma omp parallel num_threads(nthreads)
    {
        cudaSetDevice(device);
        const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        auto stage = [&]() {
            for (int c; (c = next_stage.fetch_add(1)) < nch;) {
                long long p0 = indptr[c * nc], p1 = indptr[std::min(N, (c + 1) * nc)];
                memcpy(st_data + p0, data + p0, (p1 - p0) * 4);
                memcpy(st_idx + p0, indices + p0, (p1 - p0) * 4);
                if (cudaMemcpyAsync(P.data + p0, st_data + p0, (p1 - p0) * 4, cudaMemcpyHostToDevice, G.s_up) != cudaSuccess ||
                    cudaMemcpyAsync(P.idx + p0, st_idx + p0, (p1 - p0) * 4, cudaMemcpyHostToDevice, G.s_up) != cudaSuccess ||
                    cudaEventRecord(G.ev[c], G.s_up) != cudaSuccess) cuda_err = 1;
                staged[c].store(1);
            }
        };
        auto stats = [&]() {
            std::vector<double> s(Gn, 0.0), q(Gn, 0.0);
            int e = 0, mine = 0;
            for (int c; (c = next_stat.fetch_add(1)) < nch;) {
                int r0 = c * nc, r1 = std::min(N, r0 + nc);
                for (int r = r0; r < r1 && !e; r++) {
                    long long p0 = indptr[r], p1 = indptr[r + 1];
                    int prev = -1;
                    for (long long p = p0; p < p1; p++) {
                        int g = indices[p];
                        if ((unsigned)g >= (unsigned)Gn) { e = 1; break; }
                        if (g <= prev) { e = 2; break; }
                        prev = g;
                        double v = data[p];
                        if (!std::isfinite(v)) { e = 3; break; }
                        s[g] += v; q[g] += v * v;
                    }
                }
                mine++;
            }
            if (e) err = e;
            if (mine) {
                { std::lock_guard<std::mutex> lk(red); for (int g = 0; g < Gn; g++) { sum[g] += s[g]; sq[g] += q[g]; } }
                stats_done.fetch_add(mine);  // only after merging: readers wait for this count
            }
        };
        // first half of the threads stage, the rest gather statistics; each then helps the other
        if (tid < std::max(1, nt / 2)) { stage(); stats(); } else { stats(); stage(); }
        while (stats_done.load() < nch) std::this_thread::yield();
        if (!claimed.exchange(1)) {
            if (!err) {
                std::vector<float> a(Gn), b(Gn), base(Gn);
                for (int g = 0; g < Gn; g++) {
                    double m = sum[g] / N, var = (sq[g] - sum[g] * m) / (N - 1);
                    double sd = var > 0 ? std::sqrt(var) : 0;
                    if (!(m == m) || !(sd < 1e300)) err = 3;
                    if (!(sd > 1e-12)) sd = 1;
                    if (mean) mean[g] = m;
                    if (std_out) std_out[g] = sd;
                    a[g] = (float)(1 / sd); b[g] = (float)(-m / sd);
                    base[g] = std::max(-maxv, std::min(b[g], maxv));
                }
                // (pageable source: these return once the data is staged, so the vectors can go)
                if (cudaMemcpyAsync(P.a, a.data(), Gn * 4, cudaMemcpyHostToDevice, G.s_cmp) ||
                    cudaMemcpyAsync(P.b, b.data(), Gn * 4, cudaMemcpyHostToDevice, G.s_cmp) ||
                    cudaMemcpyAsync(P.base, base.data(), Gn * 4, cudaMemcpyHostToDevice, G.s_cmp) ||
                    cublasSetStream(G.h, G.s_cmp)) cuda_err = 1;
                if (profile) timings[0] = now() - t0;
                for (int c = 0; c < nch && !err && !cuda_err; c++) {
                    while (!staged[c].load()) std::this_thread::yield();
                    if (queue_chunk(c, true)) cuda_err = 1;
                }
                cublasSetStream(G.h, 0);
            }
        }
    }
    CK(cudaStreamSynchronize(G.s_up));
    CK(cudaStreamSynchronize(G.s_cmp));
    if (err) return -err;
    CK(cuda_err.load());
    if (profile) { double t = now(); timings[1] = t - t0 - timings[0]; t0 = t; }

    // covariance of the (clipped) scaled data: C - colsum colsum^T / N; eigenvectors
    const float ninv = -1.f / N;
    CK(cublasSsyr(G.h, CUBLAS_FILL_MODE_LOWER, Gn, &ninv, P.colsum, 1, P.C, Gn));
    CK(cusolverDnSsyevd(G.sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, Gn, P.C, Gn, P.W, P.work, P.lwork, P.info));
    std::vector<float> W(Gn), cs(Gn), top((size_t)d * Gn), V((size_t)d * Gn), off(d);
    int info;
    CK(cudaMemcpy(&info, P.info, sizeof(int), cudaMemcpyDeviceToHost));
    if (info) return -4;
    CK(cudaMemcpy(W.data(), P.W, Gn * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(cs.data(), P.colsum, Gn * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(top.data(), P.C + (size_t)(Gn - d) * Gn, (size_t)d * Gn * 4, cudaMemcpyDeviceToHost));
    double tv = 0;
    for (int g = 0; g < Gn; g++) tv += W[g];
    if (total_var) *total_var = tv / (N - 1);
    for (int j = 0; j < d; j++) {  // component j = eigenvector with the j-th largest eigenvalue
        const float* v = &top[(size_t)(d - 1 - j) * Gn];
        int im = 0;
        for (int g = 1; g < Gn; g++) if (std::fabs(v[g]) > std::fabs(v[im])) im = g;
        const float sgn = v[im] < 0 ? -1.f : 1.f;  // largest loading positive (as sklearn/scanpy)
        double o = 0;
        for (int g = 0; g < Gn; g++) {
            float x = sgn * v[g];
            V[j + (size_t)g * d] = x; o += (double)x * cs[g] / N;
            if (components) components[(size_t)j * Gn + g] = x;
        }
        off[j] = (float)o;
        if (variance) variance[j] = W[Gn - 1 - j] / (N - 1);
    }
    CK(cudaMemcpy(P.V, V.data(), (size_t)d * Gn * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(P.off, off.data(), d * 4, cudaMemcpyHostToDevice));
    tick(2);

    // scores, chunk by chunk
    for (int c = 0; c < nch; c++) CK(queue_chunk(c, false));
    if (!out_dev) {
        const int nd = (int)std::max<size_t>(1, std::min<size_t>(256, (size_t)N * d * 4 / (2u << 20)));
        int cerr = 0;
        #pragma omp parallel num_threads(nthreads)
        #pragma omp single
        for (int ch = 0; ch < nd; ch++) {
            size_t e0 = (size_t)N * ch / nd * d, e1 = (size_t)N * (ch + 1) / nd * d;
            if (cudaMemcpy((float*)G.pinned + e0, P.out + e0, (e1 - e0) * 4, cudaMemcpyDeviceToHost) != cudaSuccess) cerr = 1;
            #pragma omp task firstprivate(e0, e1)
            memcpy(out + e0, (float*)G.pinned + e0, (e1 - e0) * 4);
        }
        CK(cerr);
    }
    tick(3);
    return 0;
}

// Returns 0 on success; negative = invalid input (-1 batch code out of range,
// -2 empty batch, -3 non-finite or all-zero row in PCs); positive = source
// line of a failed CUDA call.
//
// half != 0: move the data over PCIe in half precision. The PCs are uploaded
//   as float16 (the model is fitted on those), the correction term is
//   downloaded as float16 and subtracted from the caller's exact float32 PCs
//   on the CPU. Halves both transfers. The rounding is ~1e-4 relative, but it
//   can change how many iterations run, so the result can differ from the
//   exact path by as much as a different seed would.
// in_dev / out_dev != 0: `pcs` / `out` are device pointers on `device` (N x d
//   float32, row-major; they may be the same buffer). No host transfer then,
//   and the result is queued on the default stream without a final sync.
// timings (if profile): [upload+setup, k-means, harmony, download] in seconds
// info: [harmony iterations, k-means iterations, converged, half transfer used]
extern "C" int hg_run(const float* pcs, const int32_t* batch, long long N_, int d, int B, int K,
                      int max_iter, int n_clust, float block, float tol, float theta, float alpha,
                      float sigma, int km_iters, float km_tol, long long km_sample,
                      unsigned long long seed, int nthreads, int half, int profile, float* out,
                      double* timings, int* info, int device, int in_dev, int out_dev, float tau, long long chunk, int h16,
                      float km_epochs) {
    DeviceGuard dg;
    const int N = (int)N_;
    const int bs = std::max(1, std::min(N, (int)std::ceil((double)N * block)));
    const int nblk = (N + bs - 1) / bs;
    if (n_clust < 2) return -4;  // the correction is fitted on one pass and applied in the next
    if (d < 1 || K < 1 || K >= N_) return -7;
    half = half && HAVE_F16 && !in_dev && !out_dev;
    double t0 = now();
    CK(use_device(device));
    const int t = tile_rows(B, bs);  // rows per tile
    if ((long long)N + (long long)nblk * B * t > 0x7fffffffLL) return -5;
    // An (N x d) float device buffer besides the caller's arrays: for the upload
    // (host input), and for the result on its way to the host. With both, the
    // result is written over the uploaded PCs: every chunk of the last pass has
    // read its rows of them before it overwrites those same rows.
    CK(ensure(N, (long long)(N / t + (long long)nblk * B) * t, (long long)(bs / t + B) * t, d, K, B, nblk,
              !in_dev || !out_dev, !in_dev || !out_dev, h16));
    const size_t ss = h16 ? sizeof(__half) : sizeof(float);  // element size of Z and R
    auto Zat = [&](size_t row) { return (void*)((char*)G.Z + row * d * ss); };
    auto tick = [&](int slot) { if (profile) { cudaDeviceSynchronize(); double t = now(); timings[slot] = t - t0; t0 = t; } };

    // ---- upload PCs (staged through pinned memory by worker threads) while
    //      one thread builds the cell order
    while ((int)G.sev.size() < 2 * STAGE_THREADS) {
        cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); G.sev.push_back(e);
    }
    std::vector<float> Nb;
    const size_t esz = half ? 2 : 4, total = (size_t)N * d, cel = STAGE_BYTES / 4;   // elements in all, per chunk
    const long long nch = (long long)((total + cel - 1) / cel);
    const int nst = std::max(1, std::min(nthreads, STAGE_THREADS));   // staging threads
    std::atomic<long long> next(0);
    std::atomic<int> cerr(0);
    int perr = 0;
    // the order without its padding: cells in oen, their batches in klab (scratch for now)
    int* ord_u = (int*)G.oen; int* lab_u = G.klab;
    #pragma omp parallel num_threads(nthreads)
    {
        cudaSetDevice(device);
        #pragma omp single nowait
        { perr = build_orders(batch, N, B, bs, nblk, seed, Nb, ord_u, lab_u, G.lab, (int*)G.okm); }
        const int tid = omp_get_thread_num();
        bool used[2] = {false, false};
        for (long long c, k = 0; !in_dev && tid < nst && !cerr && (c = next.fetch_add(1)) < nch; k ^= 1) {
            const int s = 2 * tid + (int)k;
            char* slot = (char*)G.pinned + (size_t)s * STAGE_BYTES;
            if (used[k] && cudaEventSynchronize(G.sev[s]) != cudaSuccess) { cerr = 1; break; }   // its last upload
            const size_t e0 = (size_t)c * cel, e1 = std::min(total, e0 + cel);
            if (half) f32_to_f16(pcs + e0, (uint16_t*)slot, e1 - e0);
            else memcpy(slot, pcs + e0, (e1 - e0) * 4);
            if (cudaMemcpyAsync((char*)G.raw + e0 * esz, slot, (e1 - e0) * esz, cudaMemcpyHostToDevice, 0) != cudaSuccess ||
                cudaEventRecord(G.sev[s], 0) != cudaSuccess) { cerr = 1; break; }
            used[k] = true;
        }
    }
    if (perr < 0) return __LINE__;
    if (perr) return -perr;
    CK(cerr.load());
    std::vector<float> Prb(B);
    for (int b = 0; b < B; b++) Prb[b] = Nb[b] / (float)N;
    CK(cudaMemcpy(G.Prb, Prb.data(), B * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(G.Nb, Nb.data(), B * sizeof(float), cudaMemcpyHostToDevice));
    // per-batch theta: discounted for small batches when tau > 0 (as in brisc)
    std::vector<float> Th(B, theta);
    if (tau > 0) for (int b = 0; b < B; b++) {
        float base = Nb[b] / (K * tau); Th[b] = theta * (1.f - std::exp(-base * base));
    }
    CK(cudaMemcpy(G.Th, Th.data(), B * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemsetAsync(G.bad, 0, sizeof(int), 0));
    CK(cudaMemsetAsync(G.Onew, 0, (size_t)B * K * sizeof(float), 0));

    // ---- the tiles: every batch of every block cut into runs of at most t
    //      cells, from the number of cells of each batch in each block; then
    //      the block order with every tile filled up to t rows
    const size_t BK = (size_t)B * K, Kd = (size_t)K * d;
    std::vector<int> counts((size_t)nblk * B), toff(nblk + 1, 0), tfirst, tn, tbatch;
    CK(cudaMemsetAsync(G.counts, 0, (size_t)nblk * B * sizeof(int), 0));
    k_count<<<dim3((N + 255) / 256), 256>>>(lab_u, G.counts, N, bs, B);
    CK(cudaMemcpy(counts.data(), G.counts, (size_t)nblk * B * sizeof(int), cudaMemcpyDeviceToHost));
    int maxtiles = 1;
    for (int q = 0; q < nblk; q++) {
        int row = q * bs;
        for (int b = 0; b < B; b++) {
            const int cnt = counts[(size_t)q * B + b];
            for (int off = 0; off < cnt; off += t) {
                tfirst.push_back(row + off); tn.push_back(std::min(t, cnt - off)); tbatch.push_back(b);
            }
            row += cnt;
        }
        toff[q + 1] = (int)tfirst.size();
        maxtiles = std::max(maxtiles, toff[q + 1] - toff[q]);
    }
    const int ntiles = (int)tfirst.size();
    const int Np = ntiles * t;  // rows of the block order
    // rows of block q: [rowoff(q), rowoff(q + 1)); cells in the first q blocks: min(N, q * bs)
    auto rowoff = [&](int q) { return (size_t)toff[q] * t; };
    // tiles per chunk of the PCs: `chunk` rows if the caller says so, bounded by the memory for the sums
    const long long chunk_rows = chunk > 0 ? chunk : CHUNK_ROWS;
    const int CT = (int)std::max<long long>(1, std::min<long long>(
        maxtiles, std::min<long long>(chunk_rows / t, (long long)(TT_BYTES / (Kd * sizeof(float))))));
    CK(ensure_tiles(ntiles, maxtiles, CT, t, d, K));
    {
        std::vector<void*> ptr(std::max(ntiles, maxtiles));
        for (int i = 0; i < ntiles; i++) ptr[i] = G.W + (size_t)tbatch[i] * Kd;
        CK(cudaMemcpy(G.pA, ptr.data(), (size_t)ntiles * sizeof(void*), cudaMemcpyHostToDevice));
        for (int i = 0; i < ntiles; i++) ptr[i] = G.Wh + (size_t)tbatch[i] * Kd;
        CK(cudaMemcpy(G.pAh, ptr.data(), (size_t)ntiles * sizeof(void*), cudaMemcpyHostToDevice));
        for (int i = 0; i < maxtiles; i++) ptr[i] = (char*)G.Rb + (size_t)i * t * K * ss;
        CK(cudaMemcpy(G.pB, ptr.data(), (size_t)maxtiles * sizeof(void*), cudaMemcpyHostToDevice));
        for (int i = 0; i < CT; i++) ptr[i] = G.Pc + (size_t)i * t * d;
        CK(cudaMemcpy(G.pC, ptr.data(), (size_t)CT * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(G.tfirst, tfirst.data(), (size_t)ntiles * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(G.tn, tn.data(), (size_t)ntiles * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(G.tbatch, tbatch.data(), (size_t)ntiles * sizeof(int), cudaMemcpyHostToDevice));
    }
    k_padidx<<<dim3((Np + 255) / 256), 256>>>(ord_u, G.ord_blk, G.tfirst, G.tn, Np, t);
    k_padidx<<<dim3((Np + 255) / 256), 256>>>(lab_u, G.lab, G.tfirst, G.tn, Np, t);
    // Z: normalised, block order. The raw PCs stay where they are (the caller's
    // device array or the upload buffer, caller's cell order).
    const float* src = in_dev ? pcs : G.raw;
    if (half) rows_to(h16, (const __half*)G.raw, G.ord_blk, G.Z, nullptr, Np, d, 1);
    else rows_to(h16, src, G.ord_blk, G.Z, nullptr, Np, d, 1);
    tick(0);

    // ---- the initial centroids, from (a random sample of) Z: K random cells,
    //      then e-means (km_epochs passes) or, with km_epochs = 0, Lloyd's k-means
    {
        std::vector<int> pick(K); std::vector<float> ones(K, 1.f);
        Rng rng(seed ^ 0xABCDEF12345ull);
        // whole blocks from the front of the block order = a random sample of cells
        // (at least K cells: K distinct ones are drawn below)
        const int mb = km_sample <= 0 || km_sample >= N ? nblk :
            (int)std::min<long long>(nblk, (std::max<long long>(km_sample, K) + bs - 1) / bs);
        const int Mp = (int)rowoff(mb), M = std::min(N, mb * bs);   // rows, cells
        for (int k = 0; k < K; k++) {  // K distinct random cells (not padding rows)
            int v; bool dup;
            do {
                v = rng.below(Mp); dup = v % t >= tn[v / t];
                for (int q = 0; q < k && !dup; q++) if (pick[q] == v) dup = true;
            } while (dup);
            pick[k] = v;
        }
        CK(cudaMemcpy(G.kidx, pick.data(), K * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(G.cnt, ones.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        rows_from(h16, G.Z, G.kidx, G.Csum, nullptr, K, d, 0);
        k_cupd<<<tgrid(K), 128>>>(G.Csum, G.cnt, G.C, G.cn, K, d);
        if (km_epochs > 0) {
            // The recipe: batch size and initial step from the paper's scaling laws
            // (constants of the reference implementation, faiss/contrib/e_means),
            // the batch EMEANS_BATCH times the law's.
            auto pow2 = [](double v) { if (v <= 1) return 1.0; double lo = std::exp2(std::floor(std::log2(v))); return v / lo < 2 * lo / v ? lo : 2 * lo; };
            const double T = km_epochs, cB = d > 16 ? 0.035134 : 0.00439175;
            double Bd = pow2(EMEANS_BATCH * cB * std::pow((double)K, 0.134749) * std::pow((double)M, 0.876473) *
                             std::pow(T, 0.813344));
            Bd = std::min(Bd, d > 16 ? pow2(M / 2.0) : std::floor(M / 2.0));
            const int Bt = (int)std::max(1.0, std::min(Bd, (double)Mp));   // rows per batch
            const double alpha0 = std::min(1.0, std::max(1e-4, 0.8244 * std::pow((double)K, -0.4617) * std::pow((double)Bt, 0.9003) *
                                                         std::pow((double)M, -0.4498) * std::pow(T, -0.1057)));
            // whole passes over the sample, and before the last of them the fraction of one
            std::vector<int> erows((int)std::floor(T), Mp);
            const int part = (int)std::lround((T - std::floor(T)) * Mp);
            if (part > 0) erows.insert(erows.begin() + std::max<int>((int)erows.size() - 1, 0), part);
            if (erows.empty()) erows.push_back(Mp);
            long long total_steps = 0;
            for (int rws : erows) total_steps += (rws + Bt - 1) / Bt;
            if ((size_t)Mp * d * ss > G.capXs) { G.capXs = 0; CK(dalloc(G.Xs, ((size_t)Mp * d * ss + 3) / 4)); G.capXs = (size_t)Mp * d * ss; }
            if ((size_t)Bt * K * ss > G.capRs) { G.capRs = 0; CK(dalloc(G.Rs, ((size_t)Bt * K * ss + 3) / 4)); G.capRs = (size_t)Bt * K * ss; }
            std::vector<float> mass(K, 1.f / 65536);     // the initial mass of a centroid
            CK(cudaMemcpy(G.usage, mass.data(), K * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemsetAsync(G.psum, 0, Kd * sizeof(float), 0));
            CK(cudaMemsetAsync(G.pcnt, 0, K * sizeof(float), 0));
            CK(cudaMemsetAsync(G.Csd, 0, Kd * sizeof(double), 0));
            k_cnh<<<tgrid(K), 128>>>(G.C, G.cn, G.Yh, K, d);
            int hb = 1;
            while ((1ull << (2 * hb)) < (unsigned long long)Mp) hb++;
            long long step = 0;
            for (size_t e = 0; e < erows.size(); e++) {
                const int last = e + 1 == erows.size();
                // this pass's order of the rows (padding rows come along, flagged)
                if (h16) k_shuffle<__half><<<wgrid(Mp), 256>>>((const __half*)G.Z, G.lab, (__half*)G.Xs, G.klab, Mp, d, hb, rng.next());
                else k_shuffle<float><<<wgrid(Mp), 256>>>(G.Z, G.lab, G.Xs, G.klab, Mp, d, hb, rng.next());
                for (int begin = 0; begin < erows[e]; begin += Bt, step++) {
                    const int n = std::min(Bt, erows[e] - begin);
                    const void* Xb = (const char*)G.Xs + (size_t)begin * d * ss;
                    const double frac = (double)std::min(step, total_steps) / std::max<long long>(1, total_steps);
                    const float al = (float)(alpha0 * (0.1 + 0.9 * 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac))));
                    const int revive = (step + 1) % 5 == 0;
                    // the batch's rows to their nearest centroids, their sums and counts
                    if (h16) {
                        CK(cublasGemmEx(G.h, CUBLAS_OP_T, CUBLAS_OP_N, K, n, d, &ONE, G.Yh, CUDA_R_16F, d, Xb, CUDA_R_16F, d,
                                        &ZERO, G.Rs, CUDA_R_16F, K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        k_nearest_add<__half><<<wgrid(n), 256>>>((const __half*)G.Rs, G.cn, (const __half*)Xb, G.klab + begin, G.Csd, G.cnt, n, K, d);
                    } else {
                        CK(cublasSgemm(G.h, CUBLAS_OP_T, CUBLAS_OP_N, K, n, d, &ONE, G.C, d, (const float*)Xb, d, &ZERO, G.Rs, K));
                        k_nearest_add<float><<<wgrid(n), 256>>>(G.Rs, G.cn, (const float*)Xb, G.klab + begin, G.Csd, G.cnt, n, K, d);
                    }
                    // the moving averages step towards the batch means (the step `al` is
                    // annealed by a cosine to a tenth of its initial value)
                    k_ema<<<tgrid(K), 128>>>(G.C, G.usage, G.Csd, G.cnt, G.psum, G.pcnt, G.cn, G.Yh, K, d, al, last, !revive);
                    if (revive) {
                        k_revive<<<1, 32>>>(G.C, G.usage, G.cnt, K, d, rng.next());
                        k_cnh<<<tgrid(K), 128>>>(G.C, G.cn, G.Yh, K, d);
                    }
                }
            }
            k_close<<<tgrid(K), 128>>>(G.C, G.psum, G.pcnt, K, d);
            info[1] = (int)std::ceil(T);
        } else {
            double old = -1; int it = 0;
            for (it = 1; it <= km_iters; it++) {
                for (int q = 0; q < mb; q++) {  // a block's dot products, then its assignments
                    const size_t s = rowoff(q); const int n = (int)(rowoff(q + 1) - s);
                    CK(gemm_dot(Zat(s), n, G.C, G.Rb));
                    if (h16) k_assign<__half><<<wgrid(n), 256>>>((const __half*)G.Rb, G.cn, G.klab + s, G.okm + s, n, K, G.lab + s);
                    else k_assign<float><<<wgrid(n), 256>>>(G.Rb, G.cn, G.klab + s, G.okm + s, n, K, G.lab + s);
                }
                CK(cudaMemsetAsync(G.acc, 0, sizeof(double), 0));
                k_sum<<<dim3((Mp + 255) / 256), 256>>>(G.okm, Mp, G.acc);
                if (h16) k_accum<__half><<<dim3((unsigned)(((long long)Mp * d + 255) / 256)), 256>>>((const __half*)G.Z, G.klab, G.Csum, G.cnt, Mp, d);
                else k_accum<float><<<dim3((unsigned)(((long long)Mp * d + 255) / 256)), 256>>>(G.Z, G.klab, G.Csum, G.cnt, Mp, d);
                k_cupd<<<tgrid(K), 128>>>(G.Csum, G.cnt, G.C, G.cn, K, d);
                double sb; CK(cudaMemcpy(&sb, G.acc, sizeof(double), cudaMemcpyDeviceToHost));
                double tot = (double)M - 2 * sb;
                if (old >= 0 && old - tot < km_tol * old) break;
                old = tot;
            }
            info[1] = std::min(it, km_iters);
        }
        rows(G.C, nullptr, G.Y, nullptr, K, d, 2);  // (not 1: a zero centroid is not bad input)
    }
    int bad; CK(cudaMemcpy(&bad, G.bad, sizeof(int), cudaMemcpyDeviceToHost));
    if (bad & 1) return -3;
    if ((bad & 2) && (h16 || half)) return -6;  // a value too large for half precision
    tick(1);

    // ---- Harmony
    const float c = 2.f / sigma;
    // the objective, from the per-cell terms of the first n rows holding `cells` cells (scaled up to all)
    auto objective = [&](double& obj, int n, int cells) -> int {
        CK(cudaMemsetAsync(G.acc, 0, 3 * sizeof(double), 0));
        k_sum<<<dim3((n + 255) / 256), 256>>>(G.okm, n, G.acc);
        k_sum<<<dim3((n + 255) / 256), 256>>>(G.oen, n, G.acc + 1);
        k_div<<<tgrid(K), 128>>>(G.O, G.Prb, G.Th, G.acc + 2, B, K);
        double a[3]; CK(cudaMemcpy(a, G.acc, sizeof(a), cudaMemcpyDeviceToHost));
        obj = (2 * a[0] + sigma * a[1]) * ((double)N / cells) + sigma * a[2];
        return 0;
    };
    // The initial soft assignments, from the k-means centroids and without the
    // diversity penalty: R = softmax(c (Z Y^T - 1)), block by block, for the
    // cluster sizes O and the sums R^T Z that the first iteration starts from.
    // Only on as many blocks as hold FIRST_PASS_CELLS cells per cluster; the
    // others are taken to look like them.
    const int fb = (int)std::max<long long>(1, std::min<long long>(nblk, ((long long)FIRST_PASS_CELLS * K + bs - 1) / bs));
    CK(cudaMemsetAsync(G.Oblk, 0, nblk * BK * sizeof(float), 0));
    for (int q = 0; q < fb; q++) {
        const size_t s = rowoff(q); const int n = (int)(rowoff(q + 1) - s);
        CK(assign(Zat(s), G.Y, nullptr, G.lab + s, G.okm + s, G.oen + s, G.Oblk + q * BK, n, c, 0));
        CK(gemm_rtx(G.Rb, Zat(s), n, G.Yblk + q * Kd));
    }
    if (fb < nblk) k_extrap<<<tgrid(K), 128>>>(G.Oblk, G.Yblk, nblk, fb, N, bs, B, K, d);
    k_reset<<<tgrid(K), 128>>>(G.O, G.Oblk, G.Ysum, G.Yblk, G.Y, nblk, B, K, d);
    double prev, obj = 0; CK(objective(prev, (int)rowoff(fb), std::min(N, fb * bs)));

    // The result, caller's cell order: the caller's device array (which may be
    // the PCs themselves), or the upload buffer on its way to the host. With
    // the half-transfer path only the correction goes back, as float16.
    float* fdst = out_dev ? out : G.raw;
    int it, conv = 0, final_it = 0;
    for (it = 1; it <= max_iter; it++) {
        for (int ci = 0; ci < n_clust; ci++) {
            // The ridge regression is fitted on the pass before the last (`fit`:
            // the sums R_b^T P_b of every batch go into W) and applied in the
            // last one, to that pass's soft assignments, block by block.
            const int last = ci == n_clust - 1, fit = ci == n_clust - 2;
            if (fit) CK(cudaMemsetAsync(G.W, 0, BK * d * sizeof(float), 0));
            int ps = -1;  // previously updated block
            for (int q = 0; q < nblk; q++) {
                const size_t s = rowoff(q); const int n = (int)(rowoff(q + 1) - s);
                void* Zb = Zat(s);
                k_between<<<wgrid(K), 256>>>(G.O, G.Onew, ps < 0 ? nullptr : G.Oblk + ps * BK, G.Oblk + q * BK,
                                             G.L, G.Prb, G.Ysum, G.Ynew, ps < 0 ? nullptr : G.Yblk + ps * Kd,
                                             G.Y, B, K, d, G.Th);
                CK(assign(Zb, G.Y, G.L, G.lab + s, G.okm + s, G.oen + s, G.Onew, n, c, 1));
                CK(gemm_rtx(G.Rb, Zb, n, G.Ynew));
                ps = q;
                if (!fit && !last) continue;
                // ---- the per-batch products, on chunks of the block's tiles: the
                // chunk's rows of the PCs are gathered into Pc, R is where it is
                const int delta_only = final_it && half;  // half-transfer path: only the correction goes back
                for (int t0 = toff[q]; t0 < toff[q + 1]; t0 += CT) {
                    const int nt = std::min(CT, toff[q + 1] - t0), g = nt * t;   // tiles, rows
                    const int* idx = G.ord_blk + (size_t)t0 * t;                  // the rows' cells
                    const void* Rt = (char*)G.Rb + (size_t)(t0 - toff[q]) * t * K * ss;
                    if (fit) {
                        // W[batch] += R^T P of every tile, in one batched product
                        if (h16) {
                            if (half) rows((const __half*)G.raw, idx, (__half*)G.Pc, nullptr, g, d, 0);
                            else rows(src, idx, (__half*)G.Pc, nullptr, g, d, 0);
                            CK(cublasGemmStridedBatchedEx(G.h, CUBLAS_OP_N, CUBLAS_OP_T, d, K, t, &ONE, G.Pc, CUDA_R_16F, d,
                                                          (long long)t * d, Rt, CUDA_R_16F, K, (long long)t * K, &ZERO,
                                                          G.Tt, CUDA_R_32F, d, (long long)Kd, nt, CUBLAS_COMPUTE_32F,
                                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                        } else {
                            if (half) rows((const __half*)G.raw, idx, G.Pc, nullptr, g, d, 0);
                            else rows(src, idx, G.Pc, nullptr, g, d, 0);
                            CK(cublasSgemmStridedBatched(G.h, CUBLAS_OP_N, CUBLAS_OP_T, d, K, t, &ONE, G.Pc, d, (long long)t * d,
                                                         (const float*)Rt, K, (long long)t * K, &ZERO, G.Tt, d, (long long)Kd, nt));
                        }
                        k_tsum<<<dim3((unsigned)(((long long)nt * Kd + 255) / 256)), 256>>>(G.Tt, G.tbatch + t0, G.W, nt, (int)Kd);
                        continue;
                    }
                    // P - R W[batch] (or just R W[batch]), every tile with its batch's W
                    if (!delta_only) {
                        if (half) rows((const __half*)G.raw, idx, G.Pc, nullptr, g, d, 0);
                        else rows(src, idx, G.Pc, nullptr, g, d, 0);
                    }
                    const float* al = delta_only ? &ONE : &NEG1; const float* be = delta_only ? &ZERO : &ONE;
                    void** pBt = G.pB + (t0 - toff[q]);
                    if (h16)
                        CK(cublasGemmBatchedEx(G.h, CUBLAS_OP_N, CUBLAS_OP_N, d, t, K, al, (const void* const*)(G.pAh + t0),
                                               CUDA_R_16F, d, (const void* const*)pBt, CUDA_R_16F, K, be,
                                               (void* const*)G.pC, CUDA_R_32F, d, nt, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    else
                        CK(cublasSgemmBatched(G.h, CUBLAS_OP_N, CUBLAS_OP_N, d, t, K, al, (const float* const*)(G.pA + t0), d,
                                              (const float* const*)pBt, K, be, (float* const*)G.pC, d, nt));
                    // ... written straight to where it is needed: normalised into Z for
                    // the next iteration, or to the result (caller's order)
                    if (!final_it) rows_to(h16, (const float*)G.Pc, nullptr, Zat((size_t)t0 * t), nullptr, g, d, 2);
                    else if (delta_only) k_rows_to_half<<<wgrid(g), 256>>>(G.Pc, (__half*)G.raw, idx, g, d);
                    else rows((const float*)G.Pc, nullptr, fdst, idx, g, d, 0);
                }
                // the block's sums R^T Z with its corrected Z: the next iteration starts from them
                if (last && !final_it) CK(gemm_rtx(G.Rb, Zb, n, G.Yblk2 + q * Kd));
            }
            k_between<<<wgrid(K), 256>>>(G.O, G.Onew, G.Oblk + ps * BK, nullptr, G.L, G.Prb, G.Ysum, G.Ynew,
                                         G.Yblk + ps * Kd, G.Y, B, K, d, G.Th);
            if (last && final_it) break;
            CK(objective(obj, Np, N));
            if (!std::isfinite(obj)) return -8;  // a numerical failure: no result
            if (fit) {
                // Converged? Asked one pass before the end of the iteration (the last pass
                // has to know whether it writes the result): the objective after this pass
                // against the one at the end of the previous iteration.
                conv = prev - obj < tol * std::fabs(prev);
                final_it = conv || it == max_iter;
                k_ridge<<<tgrid((long long)K * d), 128>>>(G.W, G.O, G.Prb, G.Nb, B, K, d, alpha);
                if (h16) k_tohalf<<<tgrid((long long)BK * d), 128>>>(G.W, G.Wh, (long long)BK * d);
            }
            if (last) prev = obj;
        }
        if (final_it) break;
        // restart the clustering on the corrected Z: Ysum and Y from the blocks' new sums
        CK(cudaMemcpyAsync(G.Yblk, G.Yblk2, nblk * Kd * sizeof(float), cudaMemcpyDeviceToDevice, 0));
        k_reset<<<tgrid(K), 128>>>(G.O, G.Oblk, G.Ysum, G.Yblk, G.Y, nblk, B, K, d);
    }
    info[0] = std::min(it, max_iter); info[2] = conv; info[3] = half;
    const char* dl = (const char*)G.raw;  // what to download
    tick(2);
    if (out_dev) { if (profile) timings[3] = 0; return 0; }

    // ---- download: each staging thread copies a chunk into its slot of pinned
    //      memory and from there into the caller's array, while the others'
    //      transfers run
    cerr = 0; next = 0;
    #pragma omp parallel num_threads(nst)
    {
        cudaSetDevice(device);
        char* slot = (char*)G.pinned + (size_t)2 * omp_get_thread_num() * STAGE_BYTES;
        for (long long c; !cerr && (c = next.fetch_add(1)) < nch;) {
            const size_t e0 = (size_t)c * cel, e1 = std::min(total, e0 + cel);
            if (cudaMemcpy(slot, dl + e0 * esz, (e1 - e0) * esz, cudaMemcpyDeviceToHost) != cudaSuccess) { cerr = 1; break; }
            if (half) sub_f16(pcs + e0, (const uint16_t*)slot, out + e0, e1 - e0);
            else memcpy(out + e0, slot, (e1 - e0) * 4);
        }
    }
    CK(cerr.load());
    if (profile) { double t = now(); timings[3] = t - t0; }
    return 0;
}
