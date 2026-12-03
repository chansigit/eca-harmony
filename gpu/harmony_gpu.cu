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
//       each block the cells are sorted by batch. Clustering works on
//       contiguous slices in this order (Z, R, lab).
//   "batch order": all cells sorted by batch. The correction works on
//       contiguous per-batch slices in this order, a chunk of cells at a time
//       (the chunk's rows of R and of the PCs are gathered into Rc and Pc).
// Device memory per cell: Z (d floats) + R (K floats) + 9 ints/floats, plus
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
#include <cstring>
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

__global__ void k_tohalf(const float* x, __half* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

// One warp per row: dst[didx[i]] = src[sidx[i]] (optionally L2-normalised).
template <class S, class D>
__global__ void k_rows(const S* src, const int* sidx, D* dst, const int* didx,
                       int n, int w, int normalize, int* bad) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
    const S* s = src + (size_t)(sidx ? sidx[i] : i) * w;
    D* o = dst + (size_t)(didx ? didx[i] : i) * w;
    float inv = 1.f;
    if (normalize) {
        float q = 0;
        for (int j = lane; j < w; j += 32) { float v = tof(s[j]); q += v * v; }
        WSUM(q)
        if (lane == 0 && !(q > 0.f && q < 3.0e38f)) *bad = 1;
        inv = rsqrtf(q);
    }
    for (int j = lane; j < w; j += 32) put(&o[j], tof(s[j]) * inv);
}

// dst[didx[i]] = half(src[i]), one warp per row.
__global__ void k_rows_to_half(const float* src, __half* dst, const int* didx, int n, int w) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
    const float* s = src + (size_t)i * w; __half* o = dst + (size_t)didx[i] * w;
    for (int j = lane; j < w; j += 32) o[j] = __float2half(s[j]);
}

// One warp per cell, 32 cells per CUDA block. On entry R holds the dot
// products z.y; on exit the soft assignments
// R = softmax((2/sigma)(z.y - 1) + L[batch]). The exponents are taken relative
// to the cell's largest one, so that the largest term is exp(0) and a row
// cannot underflow to all zeros when sigma is small. Optionally writes the per-cell
// k-means and entropy terms of the objective. Also accumulates the column
// sums of the new R per (block of cells, batch) into O: the 32 cells of a CUDA
// block usually share one key (cells are sorted by batch inside a block of
// cells), so they are summed in shared memory and flushed once.
template <class T>
__global__ void k_softmax(T* R, const float* L, const int* lab, float* okm, float* oen,
                          float* O, int n, int K, int B, int bs, float c, int useL, int want) {
    extern __shared__ float sh[];
    for (int j = threadIdx.x; j < K; j += blockDim.x) sh[j] = 0;
    __syncthreads();
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    int i0 = (int)(((long long)blockIdx.x * blockDim.x) >> 5);
    int key0 = i0 < n ? (i0 / bs) * B + lab[i0] : 0;
    if (i < n) {
        T* r = R + (size_t)i * K;
        const float* l = useL ? L + (size_t)lab[i] * K : nullptr;
        int key = (i / bs) * B + lab[i];
        float* og = O + (size_t)key * K;
        float s = 0, km = 0, en = 0, inv, m = -3.0e38f;
        for (int j = lane; j < K; j += 32) m = fmaxf(m, c * (tof(r[j]) - 1.f) + (useL ? l[j] : 0.f));
        WMAX(m)
        if (K <= 128) {  // at most 4 elements per lane: keep them in registers
            float e[4]; int q = 0;
            for (int j = lane; j < K; j += 32, q++) {
                float d = tof(r[j]), a = c * (d - 1.f) + (useL ? l[j] : 0.f) - m, x = __expf(a);
                e[q] = x; s += x; km += x * (1.f - d); en += x * a;
            }
            WSUM(s)
            inv = 1.f / s; q = 0;
            for (int j = lane; j < K; j += 32, q++) {
                put(&r[j], e[q] * inv);
                float v = tof(r[j]);  // what is stored is what is counted
                if (key == key0) atomicAdd(&sh[j], v); else atomicAdd(&og[j], v);
            }
        } else {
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
        }
        if (want) {
            WSUM(km) WSUM(en)
            if (lane == 0) { okm[i] = km * inv; oen[i] = en * inv - __logf(s); }
        }
    }
    __syncthreads();
    if (i0 < n)
        for (int j = threadIdx.x; j < K; j += blockDim.x) atomicAdd(&O[(size_t)key0 * K + j], sh[j]);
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
        float inv = rsqrtf(q);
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
    float inv = rsqrtf(q);
    for (int j = 0; j < d; j++) Y[(size_t)k * d + j] = Ysum[(size_t)k * d + j] * inv;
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
__global__ void k_assign(const T* S, const float* cn, int* lab, float* best, int n, int K) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    int i = (int)(t >> 5), lane = (int)(t & 31);
    if (i >= n) return;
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
    size_t capNd = 0, capRaw = 0, capN = 0, capNK = 0, capPc = 0, capRc = 0;  // capNd, capNK in bytes
    int h16 = 0;        // Z and R stored as __half
    __half* Yh = 0;     // half copy of the centroids for the half gemm
    int d = 0, K = 0, B = 0, nblk = 0, chunk = 0;
    float *raw = 0, *Z = 0, *Pc = 0, *R = 0, *Rc = 0, *okm = 0, *oen = 0, *O = 0, *Onew = 0,
          *Oblk = 0, *L = 0, *Prb = 0, *Nb = 0, *Th = 0, *Ysum = 0, *Ynew = 0, *Yblk = 0, *Y = 0, *W = 0,
          *C = 0, *Csum = 0, *cnt = 0, *cn = 0;
    int *ord_blk = 0, *lab = 0, *bsort = 0, *ord_bs = 0, *klab = 0, *kidx = 0, *bad = 0;
    double* acc = 0;
    void* pinned = 0; size_t pinned_bytes = 0;
} G;

#define CK(x) do { if ((x) != 0) return __LINE__; } while (0)

template <class T> int dalloc(T*& p, size_t n) {
    if (p) cudaFree(p);
    p = 0;
    return cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess;
}

int ensure_pinned(size_t need) {
    if (need > G.pinned_bytes) {
        if (G.pinned) cudaFreeHost(G.pinned);
        G.pinned = 0; G.pinned_bytes = 0;
        CK(cudaHostAlloc(&G.pinned, need, cudaHostAllocDefault));
        G.pinned_bytes = need;
    }
    return 0;
}

void free_all();

// Select the device for the calling thread; buffers belong to one device at a time.
int use_device(int dev) {
    if (G.init && dev != G.dev) {
        CK(cudaSetDevice(G.dev));
        free_all();
        cublasDestroy(G.h);
        if (G.sol) { cusolverDnDestroy(G.sol); G.sol = nullptr; }
        if (G.s_up) { cudaStreamDestroy(G.s_up); cudaStreamDestroy(G.s_cmp); G.s_up = G.s_cmp = nullptr; }
        for (auto e : G.ev) cudaEventDestroy(e);
        G.ev.clear();
        G.init = false;
    }
    CK(cudaSetDevice(dev));
    if (!G.init) { CK(cublasCreate(&G.h)); G.init = true; G.dev = dev; }
    return 0;
}

// The correction step works on chunks of cells (in batch order): the chunk's
// rows of R and of the PCs are gathered into two scratch buffers. With a single
// chunk (all cells) they are gathered once per Harmony iteration; with several,
// twice, which is slower (~10-15% of the run time at 10M cells) but needs
// (K + d) floats per cell less device memory. Chunk size when memory is short:
const int CHUNK_CELLS = 1 << 21;

// host_io: whether an (N x d) float array is staged through pinned memory (not
// when both the input and the output live on the device). need_raw: whether the
// PCs are uploaded (host input) and need a device buffer of their own.
// chunk_req: cells per correction chunk; <= 0 = all cells if device memory allows,
// else CHUNK_CELLS.
// h16: store Z and R as half precision.
int ensure(long long N, int d, int K, int B, int nblk, int host_io, int need_raw, long long chunk_req, int h16) {
    // big buffers only grow; small ones are rebuilt when the shape changes
    const size_t es = h16 ? sizeof(__half) : sizeof(float);
    G.h16 = h16;
    if ((size_t)N * d * es > G.capNd) { CK(dalloc(G.Z, ((size_t)N * d * es + 3) / 4)); G.capNd = (size_t)N * d * es; }
    if (need_raw && (size_t)N * d > G.capRaw) { CK(dalloc(G.raw, N * d)); G.capRaw = (size_t)N * d; }
    if ((size_t)N > G.capN) {
        CK(dalloc(G.okm, N)); CK(dalloc(G.oen, N)); CK(dalloc(G.ord_blk, N)); CK(dalloc(G.lab, N));
        CK(dalloc(G.bsort, N)); CK(dalloc(G.ord_bs, N)); CK(dalloc(G.klab, N)); G.capN = N;
    }
    if ((size_t)N * K * es > G.capNK) { CK(dalloc(G.R, ((size_t)N * K * es + 3) / 4)); G.capNK = (size_t)N * K * es; }
    // correction scratch, sized last so that the free-memory check sees everything else
    long long chunk = chunk_req > 0 ? std::min(N, chunk_req) : N;
    if ((size_t)chunk * d > G.capPc || (size_t)chunk * K > G.capRc) {
        if (G.Pc) cudaFree(G.Pc);
        if (G.Rc) cudaFree(G.Rc);
        G.Pc = G.Rc = 0; G.capPc = G.capRc = 0;
        const long long small = std::min<long long>(N, CHUNK_CELLS);
        if (chunk_req <= 0) {
            size_t fr = 0, tot = 0;
            CK(cudaMemGetInfo(&fr, &tot));
            // keep 1 GB + 16 bytes per cell free (sort scratch, cuBLAS, the caller)
            if (fr < (size_t)N * (K + d) * sizeof(float) + ((size_t)1 << 30) + (size_t)N * 16) chunk = small;
        }
        if (dalloc(G.Pc, (size_t)chunk * d) || dalloc(G.Rc, (size_t)chunk * K)) {
            if (chunk_req > 0 || chunk <= small) return __LINE__;
            chunk = small;
            CK(dalloc(G.Pc, (size_t)chunk * d)); CK(dalloc(G.Rc, (size_t)chunk * K));
        }
        G.capPc = (size_t)chunk * d; G.capRc = (size_t)chunk * K;
    }
    G.chunk = (int)chunk;
    if (!G.bad) { CK(dalloc(G.bad, 1)); CK(dalloc(G.acc, 4)); }
    if (d != G.d || K != G.K || B != G.B || nblk != G.nblk) {
        size_t BK = (size_t)B * K, Kd = (size_t)K * d;
        CK(dalloc(G.O, BK)); CK(dalloc(G.Onew, BK)); CK(dalloc(G.Oblk, BK * nblk)); CK(dalloc(G.L, BK));
        CK(dalloc(G.Prb, B)); CK(dalloc(G.Nb, B)); CK(dalloc(G.Th, B)); CK(dalloc(G.Ysum, Kd)); CK(dalloc(G.Ynew, Kd));
        CK(dalloc(G.Yblk, Kd * nblk)); CK(dalloc(G.Y, Kd)); CK(dalloc(G.W, BK * d));
        CK(dalloc(G.C, Kd)); CK(dalloc(G.Csum, Kd)); CK(dalloc(G.cnt, K));
        CK(dalloc(G.cn, K)); CK(dalloc(G.kidx, K)); CK(dalloc(G.Yh, Kd));
    }
    G.d = d; G.K = K; G.B = B; G.nblk = nblk;
    return ensure_pinned(host_io ? (size_t)N * d * sizeof(float) : 0);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31); }
    uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
};

// Build the two cell orders on the GPU (see "Layout" at the top): a random
// permutation of the cells cut into blocks of bs cells, each block sorted by
// batch (ord_blk, lab), and the positions of that order sorted by batch (bsort,
// ord_bs). `batch` is validated and counted on the CPU. Returns 1 / 2 for a
// batch code out of range / an empty batch, -1 for a CUDA failure.
int build_orders(const int32_t* batch, int N, int B, int bs, int nblk, uint64_t seed,
                 std::vector<int>& bounds, std::vector<float>& Nb) {
    bounds.assign(B + 1, 0); Nb.resize(B);
    for (int i = 0; i < N; i++) {
        if ((uint32_t)batch[i] >= (uint32_t)B) return 1;
        bounds[batch[i] + 1]++;
    }
    for (int b = 0; b < B; b++) { if (bounds[b + 1] == 0) return 2; Nb[b] = (float)bounds[b + 1]; bounds[b + 1] += bounds[b]; }
    try {
        const dim3 g((N + 255) / 256);
        thrust::device_ptr<int> ord(G.ord_blk), bsort(G.bsort), key(G.klab);
        thrust::device_ptr<unsigned> ukey((unsigned*)G.klab);
        int* dbatch = G.ord_bs;  // scratch until the last step
        if (cudaMemcpy(dbatch, batch, (size_t)N * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        k_randkey<<<g, 256>>>((unsigned*)G.klab, N, seed * 0x2545F4914F6CDD1Dull + 0x1234567ull);
        thrust::sequence(thrust::device, ord, ord + N);
        thrust::sort_by_key(thrust::device, ukey, ukey + N, ord);
        if ((long long)nblk * B < (1LL << 31)) {
            k_blockkey<int><<<g, 256>>>(G.klab, G.ord_blk, dbatch, N, bs, B);
            thrust::stable_sort_by_key(thrust::device, key, key + N, ord);
        } else {  // many tiny blocks x many batches: 64-bit keys
            long long* k64 = nullptr;
            if (cudaMalloc(&k64, (size_t)N * sizeof(long long)) != cudaSuccess) return -1;
            k_blockkey<long long><<<g, 256>>>(k64, G.ord_blk, dbatch, N, bs, B);
            thrust::device_ptr<long long> kp(k64);
            thrust::stable_sort_by_key(thrust::device, kp, kp + N, ord);
            cudaFree(k64);
        }
        k_take<<<g, 256>>>(G.lab, dbatch, G.ord_blk, N);
        if (cudaMemcpy(G.klab, G.lab, (size_t)N * sizeof(int), cudaMemcpyDeviceToDevice) != cudaSuccess) return -1;
        thrust::sequence(thrust::device, bsort, bsort + N);
        thrust::stable_sort_by_key(thrust::device, key, key + N, bsort);
        k_take<<<g, 256>>>(G.ord_bs, G.ord_blk, G.bsort, N);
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
inline dim3 sgrid(long long n) { return dim3((unsigned)((n + 31) / 32)); }         // k_softmax: 32 cells per block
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
    k_rows<S, D><<<wgrid(n), 256>>>(src, si, dst, di, n, w, normalize, G.bad);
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
    if (G.h16) k_softmax<__half><<<sgrid(n), 1024, K * sizeof(float)>>>((__half*)R, L, lab, okm, oen, O, n, K, B, bs, c, useL, want);
    else k_softmax<float><<<sgrid(n), 1024, K * sizeof(float)>>>((float*)R, L, lab, okm, oen, O, n, K, B, bs, c, useL, want);
}

// 1 if half-precision storage is usable on the current device: tensor cores
// (compute capability >= 7.0) and a cuBLAS that accepts the two products.
int half_ok() {
    cudaDeviceProp pr; int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&pr, dev) != cudaSuccess || pr.major < 7) return 0;
    __half* a = nullptr; float* o = nullptr;
    if (cudaMalloc(&a, 64 * sizeof(__half)) != cudaSuccess || cudaMalloc(&o, 16 * sizeof(float)) != cudaSuccess) return 0;
    cudaMemset(a, 0, 64 * sizeof(__half));
    int ok = cublasGemmEx(G.h, CUBLAS_OP_T, CUBLAS_OP_N, 4, 4, 4, &ONE, a, CUDA_R_16F, 4, a + 16, CUDA_R_16F, 4, &ZERO,
                          a + 32, CUDA_R_16F, 4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS &&
             cublasGemmEx(G.h, CUBLAS_OP_N, CUBLAS_OP_T, 4, 4, 4, &ONE, a, CUDA_R_16F, 4, a + 16, CUDA_R_16F, 4, &ZERO,
                          o, CUDA_R_32F, 4, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS &&
             cudaDeviceSynchronize() == cudaSuccess;
    cudaFree(a); cudaFree(o);
    return ok;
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
    float** fs[] = {&G.raw, &G.Z, &G.Pc, &G.R, &G.Rc, &G.okm, &G.oen, &G.O, &G.Onew, &G.Oblk, &G.L,
                    &G.Prb, &G.Nb, &G.Th, &G.Ysum, &G.Ynew, &G.Yblk, &G.Y, &G.W, &G.C, &G.Csum, &G.cnt, &G.cn,
                    &P.data, &P.dense, &P.a, &P.b, &P.base, &P.C, &P.colsum, &P.ones, &P.W, &P.V,
                    &P.off, &P.out, &P.work};
    for (auto f : fs) { if (*f) cudaFree(*f); *f = 0; }
    int** is[] = {&G.ord_blk, &G.lab, &G.bsort, &G.ord_bs, &G.klab, &G.kidx, &G.bad, &P.idx, &P.info};
    for (auto f : is) { if (*f) cudaFree(*f); *f = 0; }
    if (G.acc) cudaFree(G.acc);
    G.acc = 0;
    if (G.Yh) cudaFree(G.Yh);
    G.Yh = 0;
    if (P.rowptr) cudaFree(P.rowptr);
    P.rowptr = 0;
    if (G.pinned) cudaFreeHost(G.pinned);
    G.pinned = 0; G.pinned_bytes = 0;
    G.capNd = G.capRaw = G.capN = G.capNK = G.capPc = G.capRc = 0; G.d = G.K = G.B = G.nblk = 0;
    P = PcaBuf();
}

int pca_ensure(long long nnz, long long N, int Gn, int d, int nc, int host_out) {
    if (!G.sol) CK(cusolverDnCreate(&G.sol));
    if (!G.s_up) { CK(cudaStreamCreate(&G.s_up)); CK(cudaStreamCreate(&G.s_cmp)); }
    if ((size_t)nnz > P.cap_nnz) { CK(dalloc(P.data, nnz)); CK(dalloc(P.idx, nnz)); P.cap_nnz = nnz; }
    if ((size_t)N + 1 > P.cap_rows) { CK(dalloc(P.rowptr, N + 1)); P.cap_rows = N + 1; }
    if ((size_t)nc * Gn > P.cap_dense) { CK(dalloc(P.dense, (size_t)nc * Gn)); P.cap_dense = (size_t)nc * Gn; }
    if ((size_t)nc > P.cap_ones) {
        CK(dalloc(P.ones, nc)); P.cap_ones = nc;
        std::vector<float> o(nc, 1.f);
        CK(cudaMemcpy(P.ones, o.data(), nc * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (host_out && (size_t)N * d > P.cap_out) { CK(dalloc(P.out, (size_t)N * d)); P.cap_out = (size_t)N * d; }
    if (Gn != P.Gn) {
        CK(dalloc(P.a, Gn)); CK(dalloc(P.b, Gn)); CK(dalloc(P.base, Gn)); CK(dalloc(P.colsum, Gn));
        CK(dalloc(P.W, Gn)); CK(dalloc(P.C, (size_t)Gn * Gn)); CK(dalloc(P.info, 1));
        CK(cusolverDnSsyevd_bufferSize(G.sol, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, Gn, P.C, Gn, P.W, &P.lwork));
        CK(dalloc(P.work, P.lwork));
    }
    if (Gn != P.Gn || d != P.d) { CK(dalloc(P.V, (size_t)Gn * d)); CK(dalloc(P.off, d)); }
    P.Gn = Gn; P.d = d;
    return ensure_pinned(std::max((size_t)nnz * 8, host_out ? (size_t)N * d * sizeof(float) : 0));
}

}  // namespace

extern "C" void hg_free() { if (G.init) { cudaSetDevice(G.dev); free_all(); } }

// Creates the CUDA context and library handles on `device` (the slow one-off
// part of the first call) and, if N > 0, allocates the buffers hg_run() needs
// for N cells x d PCs with host input/output.
extern "C" int hg_warmup(int device, long long N, int d, int K, int B, int nblk, int pca, int h16) {
    CK(use_device(device));
    if (pca && !G.sol) CK(cusolverDnCreate(&G.sol));
    if (N > 0) CK(ensure(N, d, K, B, nblk, 1, 1, 0, h16));
    return 0;
}

// 1 / 0: whether `device` can store Z and R in half precision; negative on error.
extern "C" int hg_half_supported(int device) {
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
extern "C" int hg_pca(const float* data, const int32_t* indices, const int64_t* indptr, long long N_,
                      int Gn, int d, float max_value, long long chunk_rows, int nthreads, int device,
                      int out_dev, int profile, float* out, float* components, float* variance,
                      double* total_var, double* timings) {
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
    std::vector<double> sum(Gn, 0.0), sq(Gn, 0.0), mean(Gn);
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
                    mean[g] = m; a[g] = (float)(1 / sd); b[g] = (float)(-m / sd);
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
                      double* timings, int* info, int device, int in_dev, int out_dev, float tau, long long chunk, int h16) {
    const int N = (int)N_;
    const int bs = std::max(1, std::min(N, (int)std::ceil((double)N * block)));
    const int nblk = (N + bs - 1) / bs;
    half = half && HAVE_F16 && !in_dev && !out_dev;
    double t0 = now();
    CK(use_device(device));
    // Host output that is not the half-transfer path needs an (N x d) float device
    // buffer: the upload buffer if there is one (each chunk of the last pass reads
    // its rows of it before overwriting them), else Z if that is float, else raw.
    CK(ensure(N, d, K, B, nblk, !in_dev || !out_dev, !in_dev || (h16 && !out_dev), chunk, h16));
    const size_t ss = h16 ? sizeof(__half) : sizeof(float);  // element size of Z and R
    auto Zat = [&](size_t row) { return (void*)((char*)G.Z + row * d * ss); };
    auto Rat = [&](size_t row) { return (void*)((char*)G.R + row * K * ss); };
    auto tick = [&](int slot) { if (profile) { cudaDeviceSynchronize(); double t = now(); timings[slot] = t - t0; t0 = t; } };

    // ---- upload PCs (staged through pinned memory by worker threads) while
    //      one thread builds the cell orders
    float* stage = (float*)G.pinned;
    uint16_t* stage16 = (uint16_t*)stage;
    std::vector<int> bounds; std::vector<float> Nb;
    const size_t rowbytes = (size_t)d * sizeof(float), esz = half ? 2 : 4;
    const int nch = (int)std::max<size_t>(1, std::min<size_t>(256, (size_t)N * rowbytes / (2u << 20)));
    int perr = 0, cerr = 0;
    #pragma omp parallel num_threads(nthreads)
    {
        cudaSetDevice(device);
        #pragma omp single nowait
        { perr = build_orders(batch, N, B, bs, nblk, seed, bounds, Nb); }
        #pragma omp for schedule(dynamic, 1) nowait
        for (int c = 0; c < (in_dev ? 0 : nch); c++) {
            size_t e0 = (size_t)N * c / nch * d, e1 = (size_t)N * (c + 1) / nch * d;
            if (half) f32_to_f16(pcs + e0, stage16 + e0, e1 - e0);
            else memcpy(stage + e0, pcs + e0, (e1 - e0) * 4);
            if (cudaMemcpyAsync((char*)G.raw + e0 * esz, (char*)stage + e0 * esz, (e1 - e0) * esz,
                                cudaMemcpyHostToDevice, 0) != cudaSuccess) cerr = 1;
        }
    }
    if (perr < 0) return __LINE__;
    if (perr) return -perr;
    CK(cerr);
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
    // Z: normalised, block order. The raw PCs stay where they are (the caller's
    // device array or the upload buffer, caller's cell order).
    const float* src = in_dev ? pcs : G.raw;
    if (half) rows_to(h16, (const __half*)G.raw, G.ord_blk, G.Z, nullptr, N, d, 1);
    else rows_to(h16, src, G.ord_blk, G.Z, nullptr, N, d, 1);
    tick(0);

    // ---- k-means on (a random sample of) Z: random cells as initial centroids, Lloyd iterations
    {
        std::vector<int> pick(K); std::vector<float> ones(K, 1.f);
        Rng rng(seed ^ 0xABCDEF12345ull);
        // whole blocks from the front of the block order = a random sample of cells
        const int M = km_sample <= 0 || km_sample >= N ? N : (int)std::min<long long>(N, (km_sample + bs - 1) / bs * bs);
        for (int k = 0; k < K; k++) {  // K distinct random positions
            int v; bool dup;
            do { v = rng.below(M); dup = false; for (int q = 0; q < k; q++) if (pick[q] == v) { dup = true; break; } } while (dup);
            pick[k] = v;
        }
        CK(cudaMemcpy(G.kidx, pick.data(), K * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(G.cnt, ones.data(), K * sizeof(float), cudaMemcpyHostToDevice));
        rows_from(h16, G.Z, G.kidx, G.Csum, nullptr, K, d, 0);
        k_cupd<<<tgrid(K), 128>>>(G.Csum, G.cnt, G.C, G.cn, K, d);
        double old = -1; int it = 0;
        for (it = 1; it <= km_iters; it++) {
            for (int s = 0; s < M; s += bs) CK(gemm_dot(Zat(s), std::min(bs, M - s), G.C, Rat(s)));
            if (h16) k_assign<__half><<<wgrid(M), 256>>>((const __half*)G.R, G.cn, G.klab, G.okm, M, K);
            else k_assign<float><<<wgrid(M), 256>>>(G.R, G.cn, G.klab, G.okm, M, K);
            CK(cudaMemsetAsync(G.acc, 0, sizeof(double), 0));
            k_sum<<<dim3((M + 255) / 256), 256>>>(G.okm, M, G.acc);
            if (h16) k_accum<__half><<<dim3((unsigned)(((long long)M * d + 255) / 256)), 256>>>((const __half*)G.Z, G.klab, G.Csum, G.cnt, M, d);
            else k_accum<float><<<dim3((unsigned)(((long long)M * d + 255) / 256)), 256>>>(G.Z, G.klab, G.Csum, G.cnt, M, d);
            k_cupd<<<tgrid(K), 128>>>(G.Csum, G.cnt, G.C, G.cn, K, d);
            double sb; CK(cudaMemcpy(&sb, G.acc, sizeof(double), cudaMemcpyDeviceToHost));
            double tot = (double)M - 2 * sb;
            if (old >= 0 && old - tot < km_tol * old) break;
            old = tot;
        }
        info[1] = std::min(it, km_iters);
        rows(G.C, nullptr, G.Y, nullptr, K, d, 1);
    }
    int bad; CK(cudaMemcpy(&bad, G.bad, sizeof(int), cudaMemcpyDeviceToHost));
    if (bad) return -3;
    tick(1);

    // ---- Harmony
    const float c = 2.f / sigma;
    const size_t BK = (size_t)B * K, Kd = (size_t)K * d;
    // (Re)start the clustering for the current Z: rebuild Ysum, Y (and O) from R.
    // first: R = softmax(c (Z Y^T - 1)) for all cells from the k-means centroids.
    // Later Harmony iterations keep the soft assignments R of the previous one
    // (as the original Harmony does; brisc recomputes them without the diversity
    // penalty, which costs a pass over R and gives the same result in practice).
    auto restart = [&](int first) -> int {
        if (first) {
            for (int s = 0; s < N; s += bs) CK(gemm_dot(Zat(s), std::min(bs, N - s), G.Y, Rat(s)));
            CK(cudaMemsetAsync(G.Oblk, 0, nblk * BK * sizeof(float), 0));
            softmax(G.R, nullptr, G.lab, G.okm, G.oen, G.Oblk, N, K, B, bs, c, 0, 1);
        }
        for (int s = 0, q = 0; s < N; s += bs, q++)
            CK(gemm_rtx(Rat(s), Zat(s), std::min(bs, N - s), G.Yblk + q * Kd));
        k_reset<<<tgrid(K), 128>>>(G.O, G.Oblk, G.Ysum, G.Yblk, G.Y, nblk, B, K, d);
        return 0;
    };
    auto objective = [&](double& obj) -> int {
        CK(cudaMemsetAsync(G.acc, 0, 3 * sizeof(double), 0));
        k_sum<<<dim3((N + 255) / 256), 256>>>(G.okm, N, G.acc);
        k_sum<<<dim3((N + 255) / 256), 256>>>(G.oen, N, G.acc + 1);
        k_div<<<tgrid(K), 128>>>(G.O, G.Prb, G.Th, G.acc + 2, B, K);
        double a[3]; CK(cudaMemcpy(a, G.acc, sizeof(a), cudaMemcpyDeviceToHost));
        obj = 2 * a[0] + sigma * a[1] + sigma * a[2];
        return 0;
    };
    CK(restart(1));
    double prev, obj = 0; CK(objective(prev));
    int it, conv = 0;
    for (it = 1; it <= max_iter; it++) {
        int ps = -1;  // previously updated block
        for (int ci = 0; ci < n_clust; ci++) {
            int last = ci == n_clust - 1;
            for (int q = 0; q < nblk; q++) {
                int s = q * bs, n = std::min(bs, N - s);
                void* Rb = Rat(s); const void* Zb = Zat(s);
                k_between<<<wgrid(K), 256>>>(G.O, G.Onew, ps < 0 ? nullptr : G.Oblk + ps * BK, G.Oblk + q * BK,
                                             G.L, G.Prb, G.Ysum, G.Ynew, ps < 0 ? nullptr : G.Yblk + ps * Kd,
                                             G.Y, B, K, d, G.Th);
                CK(gemm_dot(Zb, n, G.Y, Rb));
                softmax(Rb, G.L, G.lab + s, G.okm + s, G.oen + s, G.Onew, n, K, B, n, c, 1, last);
                CK(gemm_rtx(Rb, Zb, n, G.Ynew));
                ps = q;
            }
        }
        k_between<<<wgrid(K), 256>>>(G.O, G.Onew, G.Oblk + ps * BK, nullptr, G.L, G.Prb, G.Ysum, G.Ynew,
                                     G.Yblk + ps * Kd, G.Y, B, K, d, G.Th);
        CK(objective(obj));
        conv = prev - obj < tol * std::fabs(prev);
        const int final_it = conv || it == max_iter;
        // ---- ridge correction, chunk by chunk in batch order. Per chunk the rows
        // of R and of the raw PCs are gathered into Rc / Pc; a batch can span chunks.
        const int delta_only = final_it && half;  // half-transfer path: last pass returns only the correction
        // Final result, caller's cell order. Writing it over the PCs themselves (the
        // caller's array when out == pcs, or the upload buffer) is safe: every chunk
        // has gathered its rows before it overwrites those same rows.
        float* fdst = out_dev ? out : (in_dev && !h16 ? G.Z : G.raw);
        const int C = G.chunk;
        auto gather = [&](int j0, int n) {
            rows_from(h16, G.R, G.bsort + j0, G.Rc, nullptr, n, K, 0);
            if (half) rows((const __half*)G.raw, G.ord_bs + j0, G.Pc, nullptr, n, d, 0);
            else rows(src, G.ord_bs + j0, G.Pc, nullptr, n, d, 0);
        };
        // pass 1: W_b = Rs_b^T Ps_b for every batch
        for (int j0 = 0; j0 < N; j0 += C) {
            const int n = std::min(C, N - j0);
            gather(j0, n);
            for (int b = 0; b < B; b++) {
                const int s = std::max(bounds[b], j0), e = std::min(bounds[b + 1], j0 + n);
                if (s >= e) continue;
                CK(cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_T, d, K, e - s, &ONE, G.Pc + (size_t)(s - j0) * d, d,
                               G.Rc + (size_t)(s - j0) * K, K, s > bounds[b] ? &ONE : &ZERO, G.W + b * Kd, d));
            }
        }
        k_ridge<<<tgrid((long long)K * d), 128>>>(G.W, G.O, G.Prb, G.Nb, B, K, d, alpha);
        // pass 2: Ps_b - Rs_b W_b, written straight to where it is needed: normalised
        // into Z (block order) for the next iteration, or to the output (caller's order)
        for (int j0 = 0; j0 < N; j0 += C) {
            const int n = std::min(C, N - j0);
            if (N > C) gather(j0, n);
            for (int b = 0; b < B; b++) {
                const int s = std::max(bounds[b], j0), e = std::min(bounds[b + 1], j0 + n);
                if (s >= e) continue;
                CK(cublasSgemm(G.h, CUBLAS_OP_N, CUBLAS_OP_N, d, e - s, K, delta_only ? &ONE : &NEG1, G.W + b * Kd, d,
                               G.Rc + (size_t)(s - j0) * K, K, delta_only ? &ZERO : &ONE, G.Pc + (size_t)(s - j0) * d, d));
            }
            if (!final_it) rows_to(h16, (const float*)G.Pc, nullptr, G.Z, G.bsort + j0, n, d, 1);
            else if (half) k_rows_to_half<<<wgrid(n), 256>>>(G.Pc, (__half*)G.Z, G.ord_bs + j0, n, d);
            else rows((const float*)G.Pc, nullptr, fdst, G.ord_bs + j0, n, d, 0);
        }
        if (final_it) break;
        CK(restart(0));
        prev = obj;
    }
    info[0] = std::min(it, max_iter); info[2] = conv; info[3] = half;
    const char* dl = half ? (const char*)G.Z : (const char*)(in_dev && !h16 ? G.Z : G.raw);  // what to download
    tick(2);
    if (out_dev) { if (profile) timings[3] = 0; return 0; }

    // ---- download: GPU -> pinned staging chunk by chunk, worker threads move
    //      finished chunks into the caller's array meanwhile
    cerr = 0;
    #pragma omp parallel num_threads(nthreads)
    #pragma omp single
    for (int ch = 0; ch < nch; ch++) {
        size_t e0 = (size_t)N * ch / nch * d, e1 = (size_t)N * (ch + 1) / nch * d;
        if (cudaMemcpy((char*)stage + e0 * esz, dl + e0 * esz, (e1 - e0) * esz,
                       cudaMemcpyDeviceToHost) != cudaSuccess) cerr = 1;
        #pragma omp task firstprivate(e0, e1)
        {
            if (half) sub_f16(pcs + e0, stage16 + e0, out + e0, e1 - e0);
            else memcpy(out + e0, stage + e0, (e1 - e0) * 4);
        }
    }
    CK(cerr);
    if (profile) { double t = now(); timings[3] = t - t0; }
    return 0;
}
