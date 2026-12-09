// The CPU implementation behind `eharmonize`: the same Harmony model as brisc (brisc_kernel.pyx), laid out like the GPU
// version (gpu/harmony_gpu.cu). Called by the Python module (fast.pyx) and by the C entry (capi.cpp).
//
// - The cells are physically reordered once into "block order": a random permutation cut into blocks, each block
//   sorted by batch. A copy of the PCs and the normalised PCs `Z` are stored in that order, so every pass reads and
//   writes memory sequentially instead of gathering one random row per cell.
// - A block's diversity penalty is computed once per block, from the counts without that block's own cells (brisc:
//   once per chunk of ~256 cells, without that chunk's cells). The centroids are updated after every block.
// - The soft assignments `R` (cells x clusters, the largest array of Harmony) are never stored. A chunk of them lives
//   in cache while its sums are taken, and the correction is applied to it there: the ridge regression is fitted on
//   the sums of one clustering pass and applied to the soft assignments of the next, the iteration's last. The two
//   passes see the same `Z` and differ only by one more round of centroid updates, so the embedding differs from the
//   exact fit's by a fraction of what another seed changes.
// - Whether an iteration is the last is therefore decided one pass before its end (the last pass must know whether it
//   writes the result): its objective after the fitting pass is compared with the previous iteration's final one.
// - The first, penalty-free assignment pass only visits enough blocks to estimate the cluster sizes and centroids
//   (each block is a random sample).
//
// Results are repeatable for a given seed, whatever the number of threads: the sums are taken per group of chunks, and
// the groups do not depend on it.
//
// This file is built with -ffast-math (-Ofast): tests for NaN and infinity are made on the bits, and the few
// computations that must not depend on how the compiler orders them are done in double or one operation at a time.
// A running sum declared `volatile` is one of those: -ffast-math lets the compiler reorder a float sum to vectorise
// it, or fuse each product into the addition (FMA), and whether it does depends on its version, on what CPU it tunes
// for and on the code around the loop; a value that goes through memory is rounded there, and a sum of such values
// is taken in the order written. (They are the short sums over a centroid's PCs or over the blocks, not the hot loops.)
// Up to 0.2.7 a centroid's sum of squares was left to the compiler, and the two sets of wheels came out differently:
// gcc 14 with its generic tuning rounded each square before adding it, gcc 10 tuned for Haswell fused it into the
// addition. A build that defines ECA_HARMONY_FUSED_SUMS does the latter (the wheels for glibc 2.17 do, to keep
// their results), any other build the former.
#include "core.h"

#include <cmath>
#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

#include "gemm_kernels.h"

#if defined(__AVX__)
#include <immintrin.h>
// copy with non-temporal stores: the destination is not read into the cache first
static inline void stream_copy(float* dst, const float* src, size_t n) {
    size_t i = 0;
    while (i < n && ((uintptr_t)(dst + i) & 31)) { dst[i] = src[i]; i++; }
    for (; i + 8 <= n; i += 8) _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
    for (; i < n; i++) dst[i] = src[i];
    _mm_sfence();
}
#else
static inline void stream_copy(float* dst, const float* src, size_t n) { memcpy(dst, src, n * sizeof(float)); }
#endif
// float16 <-> float32, for precision='half' (the two working arrays stored as float16)
#if defined(__F16C__)
#define FAST_HAVE_F16C 1
static inline void half_to_float(float* dst, const uint16_t* src, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src + i))));
    for (; i < n; i++) dst[i] = _cvtsh_ss(src[i]);
}
static inline void float_to_half(uint16_t* dst, const float* src, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    for (; i < n; i++) dst[i] = _cvtss_sh(src[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}
#else
#define FAST_HAVE_F16C 0
static inline void half_to_float(float* dst, const uint16_t* src, size_t n) {}
static inline void float_to_half(uint16_t* dst, const float* src, size_t n) {}
#endif
// A batch's log diversity penalty for a block, L = theta log((E + 1) / (O + E + 1)),
// with O the batch's counts without the block's own (Oq) and E = prb * cs
// its expected ones; and a batch's part of the diversity term of the
// objective. Plain loops over the clusters with nothing in the way of
// taking the logs 8 or 16 at a time.
static inline void penalty_row(float* __restrict__ L, const float* __restrict__ O, const float* __restrict__ Oq,
                               const float* __restrict__ cs, float prb, float theta, int K) {
    for (int k = 0; k < K; k++) {
        float o = O[k] - Oq[k]; o = o > 0 ? o : 0;
        float e = prb * cs[k];
        L[k] = theta * logf((e + 1.f) / (o + e + 1.f));
    }
}
static inline float diversity_row(const float* __restrict__ O, const float* __restrict__ cs, float prb, int K) {
    float tot = 0;
    for (int k = 0; k < K; k++) {
        float e = prb * cs[k];
        tot += O[k] * logf((O[k] + e + 1.f) / (e + 1.f));
    }
    return tot;
}
// e-means: a += x, and the step of a moving-average centroid towards its
// batch mean, c += w (s / n - c), with the batch sum s also added to p
static inline void add_row(float* __restrict__ a, const float* __restrict__ x, int d) {
    for (int j = 0; j < d; j++) a[j] += x[j];
}
// (in double, so that whether the compiler fuses it into FMAs does not show)
static inline void ema_step(float* __restrict__ c, const float* __restrict__ s, double* __restrict__ p,
                            float inv_n, float w, int d) {
    for (int j = 0; j < d; j++) c[j] = (float) (c[j] + (double) w * ((double) s[j] * inv_n - c[j]));
    if (p) for (int j = 0; j < d; j++) p[j] += s[j];
}
// The caller's PCs are read where they are: `base` points at their first
// element, rows are `step` bytes apart and contiguous, of float or double.
// fetch_row: row k as d floats; prefetch_row: bring it into the cache
// (rows are read in an unpredictable order).
static inline void fetch_row(const char* base, ptrdiff_t step, int dbl, long k, int d, float* dst) {
    const char* p = base + k * step;
    if (dbl) {
        const double* x = (const double*) p;
        for (int j = 0; j < d; j++) dst[j] = (float) x[j];
    } else {
        memcpy(dst, p, (size_t) d * sizeof(float));
    }
}
static inline void prefetch_row(const char* base, ptrdiff_t step, int dbl, long k, int d) {
#if defined(__GNUC__) || defined(__clang__)
    const char* p = base + k * step;
    for (int i = 0, n = d * (dbl ? 8 : 4); i < n; i += 64) __builtin_prefetch(p + i);
#endif
}

#if defined(__linux__) && defined(_OPENMP)
#include <pthread.h>
#include <sched.h>
// When the team has one thread per CPU of the calling thread's set, thread t
// runs only on the t-th of those CPUs until eh_unpin gives every thread the
// set back (eca-neighbors' and eca-umap's rule). Unpinned, the threads that
// spin at the barriers get stacked on one CPU by the scheduler now and then:
// on 16 CPUs of a shared node 15 of 40 runs on 440,000 cells took 0.5-2.4 s
// instead of 0.28 s. With fewer threads nothing is pinned, nor inside a
// parallel region. Returns the saved set, or NULL when nothing was pinned.
void* eh_pin(int threads) {
    cpu_set_t* set = (cpu_set_t*) malloc(sizeof(cpu_set_t));
    if (!set) return NULL;
    if (threads < 2 || omp_in_parallel() || sched_getaffinity(0, sizeof(*set), set) ||
        CPU_COUNT(set) != threads) { free(set); return NULL; }
    int cpus[CPU_SETSIZE], nc = 0, full = 0;
    for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, set)) cpus[nc++] = c;
    #pragma omp parallel num_threads(threads)
    {
        if (omp_get_num_threads() == threads) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(cpus[omp_get_thread_num()], &one);
            pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
        }
        #pragma omp master
        full = omp_get_num_threads() == threads;
    }
    if (!full) { free(set); return NULL; }
    return set;
}
void eh_unpin(int threads, void* saved) {
    if (!saved) return;
    #pragma omp parallel num_threads(threads)
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), (cpu_set_t*) saved);
    free(saved);
}
#else
void* eh_pin(int threads) { return NULL; }
void eh_unpin(int threads, void* saved) {}
#endif

static eh_sgemm_t blas_sgemm = NULL;
void eh_set_sgemm(eh_sgemm_t sgemm) { blas_sgemm = sgemm; }
int eh_kernel_level(void) { return gk_level(); }
int eh_have_f16c(void) { return FAST_HAVE_F16C; }
void eh_half_to_float(float* dst, const uint16_t* src, size_t n) { half_to_float(dst, src, n); }

// The working arrays of one call, freed together. zeros: as from calloc; raw: not initialised; aligned: zeroed, on a
// 64-byte boundary (the kernels' rows start on vector boundaries). `ok` turns false when one could not be had.
struct Arrays {
    void* owned[40];
    int count = 0;
    bool ok = true;
    ~Arrays() { for (int i = 0; i < count; i++) free(owned[i]); }
    void* keep(void* p) {
        if (!p || count == 40) { free(p); ok = false; return NULL; }
        return owned[count++] = p;
    }
    template <class T> T* zeros(size_t n) { return (T*) keep(calloc(n ? n : 1, sizeof(T))); }
    template <class T> T* raw(size_t n) { return (T*) keep(malloc((n ? n : 1) * sizeof(T))); }
    float* aligned(size_t n) {
        void* p = NULL;
        size_t bytes = (n * sizeof(float) + 63) / 64 * 64 + 64;
        if (posix_memalign(&p, 64, bytes)) p = NULL;
        if (p) memset(p, 0, bytes);
        return (float*) keep(p);
    }
};

static inline int imin(int a, int b) { return b < a ? b : a; }
static inline int imax(int a, int b) { return b > a ? b : a; }

static inline unsigned long long mix(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline bool bad_norm(float q) {
    // Whether a row's sum of squares q is zero, overflowed (3e38 or more),
    // infinite or NaN. Tested on the bits: this file is built with
    // -ffast-math, under which a comparison may assume q is not NaN, and gcc 14
    // compiles `not (q > 0 and q < 3e38)` to let NaN through. For q >= 0 the
    // bits order like the values; 0x7f61b1e6 is 3e38f, and inf and NaN lie above.
    unsigned int u;
    memcpy(&u, &q, sizeof(float));
    u &= 0x7fffffff;
    return u == 0 || u >= 0x7f61b1e6;
}

static inline float inv_norm(float q) {
    // 1 / sqrt(q) for a row's sum of squares, 0 for a zero row: a centroid
    // whose cells cancel out (or a corrected row that is exactly zero) stays
    // zero instead of becoming NaN, and is then equally far from every cell.
    // In double: under -Ofast a float 1/sqrt becomes rsqrt plus a Newton step,
    // whose bits differ between Intel and AMD CPUs.
    return q > 0.0 ? (float) (1.0 / std::sqrt((double) q)) : 0.0;
}

static inline float sum_squares(const float* x, int n) {
    // in the order of the elements; each square rounded and then added, or fused into the addition (see the top of
    // this file)
    volatile float sum = 0;
    for (int j = 0; j < n; j++) {
#ifdef ECA_HARMONY_FUSED_SUMS
        sum = __builtin_fmaf(x[j], x[j], sum);
#else
        volatile float square = x[j] * x[j];
        sum = sum + square;
#endif
    }
    return sum;
}

static inline bool finite64(double x) {
    // (on the bits: under -ffast-math a comparison may assume x is finite)
    unsigned long long u;
    memcpy(&u, &x, sizeof(double));
    return (u >> 52 & 0x7ff) != 0x7ff;
}

static inline unsigned long long permute(unsigned long long i, unsigned long long n, int half, unsigned long long key) {
    // Pseudo-random permutation of [0, n): a 4-round Feistel network on
    // 2 * half bits, re-applied until the result is below n ("cycle walking").
    // Unlike a shuffle it can be evaluated for every index independently.
    unsigned long long mask = (1ULL << half) - 1, l, r, t;
    while (true) {
        l = i >> half;
        r = i & mask;
        for (int rnd = 0; rnd < 4; rnd++) {
            t = l ^ (mix(r + key + (unsigned long long) rnd * 0x9E3779B97F4A7C15ULL) & mask);
            l = r;
            r = t;
        }
        i = (l << half) | r;
        if (i < n) return i;
    }
}

int eh_prepare(const char* base, ptrdiff_t step, int dbl, int N, int d, const int* batch, int B, int bs,
               unsigned long long seed, int* order, int* lab, float* P, uint16_t* Ph, float* Z, uint16_t* Zh, int h16,
               float half_limit, int num_threads) {
    // (block counts in 64 bits: N + bs can pass 2**31)
    const int nblk = (int) (((long long) N + bs - 1) / bs);
    int bad = 0, half = 1, failed = 0;
    const unsigned long long key = mix(seed * 0x2545F4914F6CDD1DULL + 1234567);
    int* perm = (int*) malloc((size_t) (N ? N : 1) * sizeof(int));
    if (perm == NULL) return -1;
    while ((1ULL << (2 * half)) < (unsigned long long) N) half += 1;
    #pragma omp parallel for schedule(static) num_threads(num_threads)
    for (int i = 0; i < N; i++) perm[permute(i, N, half, key)] = i;
    // counting sort by batch inside each block
    #pragma omp parallel num_threads(num_threads)
    {
        int* cur = (int*) malloc((size_t) (B + 1) * sizeof(int));
        #pragma omp for schedule(dynamic)
        for (int q = 0; q < nblk; q++) {
            if (cur == NULL) continue;
            const int s = q * bs, e = imin(N, s + bs);
            memset(cur, 0, (size_t) (B + 1) * sizeof(int));
            for (int p = s; p < e; p++) cur[batch[perm[p]] + 1] += 1;
            for (int b = 0; b < B; b++) cur[b + 1] += cur[b];
            for (int p = s; p < e; p++) {
                const int k = perm[p], b = batch[k];
                order[s + cur[b]] = k;
                lab[s + cur[b]] = b;
                cur[b] += 1;
            }
        }
        if (cur == NULL) {
            #pragma omp atomic write
            failed = 1;
        }
        free(cur);
    }
    free(perm);
    if (failed) return -1;
    // the rows, fetched from wherever the order says (hence the prefetch)
    #pragma omp parallel num_threads(num_threads) reduction(|:bad)
    {
        float* row = (float*) malloc((size_t) 2 * d * sizeof(float));
        float* zrow = row + d;
        #pragma omp for schedule(static)
        for (int p = 0; p < N; p++) {
            if (row == NULL) continue;
            if (p + 8 < N) prefetch_row(base, step, dbl, order[p + 8], d);
            fetch_row(base, step, dbl, order[p], d, row);
            // in double: the products are exact there, so the order the
            // compiler sums them in no longer shows in the float result
            // (e-means would enlarge a last-bit difference)
            double dnorm = 0;
            for (int j = 0; j < d; j++) dnorm = dnorm + (double) row[j] * row[j];
            float norm = (float) dnorm;
            if (bad_norm(norm)) bad |= 1;
            norm = dnorm > 0 ? (float) (1 / std::sqrt(dnorm)) : 0;
            if (h16) {
                float amax = 0;
                for (int j = 0; j < d; j++) { const float v = std::abs(row[j]); amax = v > amax ? v : amax; }
                if (amax >= half_limit) bad |= 2;
                float_to_half(Ph + (size_t) p * d, row, d);
                for (int j = 0; j < d; j++) zrow[j] = row[j] * norm;
                float_to_half(Zh + (size_t) p * d, zrow, d);
            } else {
                memcpy(P + (size_t) p * d, row, (size_t) d * sizeof(float));
                float* z = Z + (size_t) p * d;
                for (int j = 0; j < d; j++) z[j] = row[j] * norm;
            }
        }
        if (row == NULL) bad |= 4;
        free(row);
    }
    return bad & 4 ? -1 : bad;
}

// The three products of the loop, on a chunk of n cells: with the hand-written
// kernels (kl = 2 for AVX-512, 1 for AVX2) or, with kl = 0, the BLAS. R is n
// rows Kp floats apart either way, and the sums are transposed, [PC][cluster]
// with rows of Kp floats (Kp = K without the kernels).

static inline void mm_dot(int kl, const float* Z, int n, int d, int K, int Kp, float c, const float* Y,
                          const float* Yt, float* R) {
    // R = c Z Y^T (Yt is c Y^T, padded)
    char tN = 'N', tT = 'T';
    float zero = 0;
    if (kl) gk_dot(kl, Z, n, d, Yt, Kp, R, Kp, K);
    else blas_sgemm(&tT, &tN, &K, &n, &d, &c, (float*) Y, &d, (float*) Z, &d, &zero, R, &Kp);
}

static inline void mm_sum(int kl, const float* X, const float* R, int n, int d, int K, int Kp, float* At) {
    // At[d][Kp] += X^T R
    char tN = 'N', tT = 'T';
    float one = 1;
    if (kl) gk_sum(kl, X, R, Kp, n, d, K, At, Kp);
    else blas_sgemm(&tN, &tT, &K, &d, &n, &one, (float*) R, &Kp, (float*) X, &d, &one, At, &Kp);
}

static inline void mm_apply(int kl, float* Z, const float* R, int n, int d, int K, int Kp, const float* W) {
    // Z -= R W, W as [cluster][PC]
    char tN = 'N';
    float one = 1, neg1 = -1;
    if (kl) gk_apply(kl, Z, R, Kp, n, d, K, W, d);
    else blas_sgemm(&tN, &tN, &d, &n, &K, &neg1, (float*) W, &d, (float*) R, &Kp, &one, Z, &d);
}

// K distinct random rows of X as the first centroids (the same draw for Lloyd's algorithm and e-means)
static inline void random_rows(const float* X, int M, int d, float* Y, int K, int* pick, unsigned long long* state) {
    for (int k = 0; k < K; k++) {
        while (true) {
            *state += 0x9E3779B97F4A7C15ULL;
            pick[k] = (int) (((mix(*state) >> 32) * (unsigned long long) M) >> 32);
            bool dup = false;
            for (int q = 0; q < k; q++)
                if (pick[q] == pick[k]) dup = true;
            if (!dup) break;
        }
        for (int j = 0; j < d; j++) Y[(size_t) k * d + j] = X[(size_t) pick[k] * d + j];
    }
}

// Lloyd's k-means on the rows of `X` (unit length), the way the GPU version
// does it: the rows of `Y` (clusters x PCs) start as distinct random rows of
// `X` and end as the centroids (the means of their cells; a cluster that
// loses all its cells keeps its centroid). Stops when the sum of squared
// distances falls by less than `tol`, relatively, or after `max_iter`
// iterations; returns how many it did.
//
// The assignment step is the product of the main loop (`mm_dot`), on chunks
// in parallel; the result is repeatable for a given seed, whatever the
// number of threads.
int eh_kmeans(int kl, const float* X, int M, int d, float* Y, int K, int max_iter, float tol, unsigned long long seed,
              int num_threads) {
    const int T = num_threads;
    const int Kp = kl ? gk_pad(kl, K) : K;
    const int CH = 256, nch = (int) (((long long) M + CH - 1) / CH);
    int it = 0;
    const float one = 1;
    double tot, old = -1;
    unsigned long long state = seed * 0x9E3779B97F4A7C15ULL + 0x1234567;
    Arrays arrays;
    float* Yt = arrays.aligned((size_t) d * Kp);
    float* cn = arrays.zeros<float>(K);                   // half the squared norms
    float* Rbuf = arrays.aligned((size_t) T * CH * Kp);
    // per group of chunks (as in run, independent of the number of threads):
    // sums, counts, and the sum of the best scores
    const int G = imin(128, nch);
    float* Csum = arrays.zeros<float>((size_t) G * K * d);
    float* cnt = arrays.zeros<float>((size_t) G * K);
    double* best = arrays.zeros<double>((size_t) G * 8);
    int* pick = arrays.zeros<int>(K);
    if (!arrays.ok) return -1;
    random_rows(X, M, d, Y, K, pick, &state);
    for (int iteration = 1; iteration <= max_iter; iteration++) {
        it = iteration;
        for (int k = 0; k < K; k++) {
            float v = 0;
            for (int j = 0; j < d; j++) {
                v = v + Y[(size_t) k * d + j] * Y[(size_t) k * d + j];
                Yt[(size_t) j * Kp + k] = Y[(size_t) k * d + j];
            }
            cn[k] = ((float) 0.5) * v;
        }
        #pragma omp parallel num_threads(T)
        {
            float* rb = Rbuf + (size_t) omp_get_thread_num() * CH * Kp;
            #pragma omp for schedule(dynamic)
            for (int g = 0; g < G; g++) {
                memset(Csum + (size_t) g * K * d, 0, (size_t) K * d * sizeof(float));
                memset(cnt + (size_t) g * K, 0, (size_t) K * sizeof(float));
                best[(size_t) g * 8] = 0;
                for (int ch = g * nch / G, ch_end = (g + 1) * nch / G; ch < ch_end; ch++) {
                    const int s = ch * CH;
                    const int n = imin(M, s + CH) - s;
                    mm_dot(kl, X + (size_t) s * d, n, d, K, Kp, one, Y, Yt, rb);
                    for (int i = 0; i < n; i++) {
                        // the nearest centroid: the largest x.c - |c|^2 / 2
                        const float* r = rb + (size_t) i * Kp;
                        float m = r[0] - cn[0];
                        int a = 0;
                        for (int j = 1; j < K; j++) {
                            const float v = r[j] - cn[j];
                            if (v > m) {
                                m = v;
                                a = j;
                            }
                        }
                        best[(size_t) g * 8] += m;
                        cnt[(size_t) g * K + a] += 1;
                        float* cs = Csum + ((size_t) g * K + a) * d;
                        const float* x = X + (size_t) (s + i) * d;
                        for (int j = 0; j < d; j++) cs[j] = cs[j] + x[j];
                    }
                }
            }
        }
        tot = 0;
        for (int t = 0; t < G; t++) tot += best[(size_t) t * 8];
        for (int t = 1; t < G; t++) {   // (group order, along the rows)
            for (int k = 0; k < K; k++) cnt[k] += cnt[(size_t) t * K + k];
            for (int j = 0; j < K * d; j++) Csum[j] += Csum[(size_t) t * K * d + j];
        }
        tot = M - 2.0 * tot;   // sum of squared distances (the rows have unit length)
        for (int k = 0; k < K; k++) {
            float m = cnt[k];
            if (m > 0) {
                m = ((float) 1) / m;
                for (int j = 0; j < d; j++) Y[(size_t) k * d + j] = Csum[(size_t) k * d + j] * m;
            }
        }
        if (old >= 0 && old - tot < tol * old) break;
        old = tot;
    }
    return imin(it, max_iter);
}

// One IEEE operation at a time, in the order written, whatever -ffast-math would make of the whole expression: the
// recipe of e-means was computed that way (by Python) before this code was moved here, and its results select a batch
// size and a step.
static double times(double a, double b) { volatile double x = a, y = b; volatile double r = x * y; return r; }
static double over(double a, double b) { volatile double x = a, y = b; volatile double r = x / y; return r; }

// the power of two nearest to `value` in ratio, at least 1
static long long pow2(double value) {
    if (value <= 1) return 1;
    const double low = exp2(floor(log2(value)));
    return over(value, low) < over(2 * low, value) ? (long long) low : (long long) (2 * low);
}

// e-means (Bessa et al. 2026, arXiv:2611.09501, Algorithm 1) on the rows of
// `X`: mini-batch k-means in which every centroid is an exponential moving
// average of the cells assigned to it. The rows of `Y` (clusters x PCs)
// start as distinct random rows of `X`; then, for `num_epochs` passes over
// the rows in a fresh random order, each batch is assigned to its nearest
// centroids and those move towards their batch means,
//
//     N_j <- (1 - a) N_j + a n_j,    c_j <- c_j + (a n_j / N_j) (mean_j - c_j),
//
// with the step a annealed by a cosine from a0 to a0 / 10. The batch size and
// a0 come from the paper's fitted scaling laws (the constants are those of
// the reference implementation, faiss/contrib/e_means), with the batch
// `batch_factor` times the law's (fast.pyx, EMEANS_BATCH). Every five updates,
// centroids whose mass N_j is below a tenth of the mean are moved onto busy
// ones, drawn in proportion to their mass, splitting those in two. At the
// end each centroid is the plain mean of the cells the last pass assigned to
// it. Returns the batch size.
//
// A batch is assigned in parallel, with the product of the main loop
// (`mm_dot`); the result is repeatable for a given seed, whatever the
// number of threads. The paper reaches the loss of Lloyd's algorithm at convergence in
// a few passes.
int eh_emeans(int kl, const float* X, int M, int d, float* Y, int K, double num_epochs, double batch_factor,
              unsigned long long seed, int num_threads) {
    const int T = num_threads;
    const int Kp = kl ? gk_pad(kl, K) : K;
    const int CH = 256;
    int half = 1, total_steps = 0, step = 0;
    const int whole = (int) num_epochs;
    const float one = 1;
    unsigned long long state = seed * 0x9E3779B97F4A7C15ULL + 0x1234567;
    // ---- the recipe: batch size and initial step from the scaling laws
    const double law0 = d > 16 ? 0.035134 : 0.00439175, law1 = 0.134749, law2 = 0.876473, law3 = 0.813344;
    const double raw = times(times(times(law0, pow((double) K, law1)), pow((double) M, law2)), pow(num_epochs, law3));
    const long long by_law = pow2(times(raw, batch_factor));
    const long long cap = d > 16 ? pow2((double) (M / 2)) : M / 2;
    long long batch = cap < by_law ? cap : by_law;
    batch = M < batch ? M : batch;
    const int B = (int) (batch > 1 ? batch : 1);
    double alpha0 = times(times(times(times(0.8244, pow((double) K, -0.4617)), pow((double) B, 0.9003)),
                                pow((double) M, -0.4498)), pow(num_epochs, -0.1057));
    alpha0 = 1e-4 > alpha0 ? 1e-4 : alpha0;
    alpha0 = 1.0 < alpha0 ? 1.0 : alpha0;
    Arrays arrays;
    // whole passes, then a last, partial one if num_epochs has a fraction (placed before the last whole one)
    int* erows = arrays.zeros<int>((size_t) whole + 2);
    if (!arrays.ok) return -1;
    int nepoch = 0;
    const int partial = num_epochs > whole ? (int) nearbyint((num_epochs - whole) * M) : 0;
    const int partial_at = imax(whole - 1, 0);
    for (int e = 0; e < whole + 1; e++) {
        if (e == partial_at && partial > 0) erows[nepoch++] = partial;
        if (e < whole && M > 0) erows[nepoch++] = M;
    }
    if (nepoch == 0) erows[nepoch++] = M;
    for (int e = 0; e < nepoch; e++) total_steps += (erows[e] + B - 1) / B;

    float* Yt = arrays.aligned((size_t) d * Kp);
    float* cn = arrays.zeros<float>(K);                     // half the squared norms
    double* usage = arrays.raw<double>(K);                  // the masses N_j
    float* Rbuf = arrays.aligned((size_t) T * CH * Kp);
    float* Xb = arrays.raw<float>((size_t) B * d);          // the batch's rows,
    int* label = arrays.zeros<int>(B);                      // ... their nearest centroids,
    float* bsum = arrays.zeros<float>((size_t) K * d);      // ... and per centroid their sum
    double* psum = arrays.zeros<double>((size_t) K * d);    // the last pass's sums, counts
    double* pcnt = arrays.zeros<double>(K);
    double* bcnt = arrays.zeros<double>(K);
    double* keys = arrays.zeros<double>(K);
    int* pick = arrays.zeros<int>(K);
    int* unused = arrays.zeros<int>(K);
    if (!arrays.ok) return -1;
    for (int k = 0; k < K; k++) usage[k] = 0x1p-16;
    while ((1ULL << (2 * half)) < (unsigned long long) M) half += 1;
    random_rows(X, M, d, Y, K, pick, &state);
    for (int e = 0; e < nepoch; e++) {
        const bool last = e == nepoch - 1;
        const int rows = erows[e];
        state += 0x9E3779B97F4A7C15ULL;
        const unsigned long long key = mix(state);   // this pass's order of the rows
        int begin = 0;
        while (begin < rows) {
            const int bsz = imin(B, rows - begin);
            const int nch = (bsz + CH - 1) / CH;
            for (int k = 0; k < K; k++) {
                double dv = 0;   // (in double, as in prepare)
                for (int j = 0; j < d; j++) {
                    dv = dv + (double) Y[(size_t) k * d + j] * Y[(size_t) k * d + j];
                    Yt[(size_t) j * Kp + k] = Y[(size_t) k * d + j];
                }
                cn[k] = (float) (0.5 * dv);
            }
            // ---- the batch: fetch its rows and find their nearest centroids
            // (in parallel; a batch is a few chunks)
            #pragma omp parallel for schedule(static) num_threads(T)
            for (int ch = 0; ch < nch; ch++) {
                const int n = imin(bsz, (ch + 1) * CH) - ch * CH;
                for (int i = 0; i < n; i++)
                    memcpy(Xb + (size_t) (ch * CH + i) * d,
                           X + (size_t) (int) permute(begin + ch * CH + i, M, half, key) * d,
                           (size_t) d * sizeof(float));
                float* rb = Rbuf + (size_t) omp_get_thread_num() * CH * Kp;
                mm_dot(kl, Xb + (size_t) ch * CH * d, n, d, K, Kp, one, Y, Yt, rb);
                for (int i = 0; i < n; i++) {
                    // the largest x.c - |c|^2 / 2
                    const float* r = rb + (size_t) i * Kp;
                    float m = r[0] - cn[0];
                    int a = 0;
                    for (int j = 1; j < K; j++) {
                        const float v = r[j] - cn[j];
                        if (v > m) {
                            m = v;
                            a = j;
                        }
                    }
                    label[ch * CH + i] = a;
                }
            }
            // ---- its sums and counts per centroid
            memset(bsum, 0, (size_t) K * d * sizeof(float));
            for (int k = 0; k < K; k++) bcnt[k] = 0;
            for (int i = 0; i < bsz; i++) {
                const int a = label[i];
                bcnt[a] += 1;
                add_row(bsum + (size_t) a * d, Xb + (size_t) i * d, d);
            }
            // ---- the moving averages take a step towards the batch means
            const double alpha = alpha0 * (0.1 + (0.9 * 0.5) * (1.0 + std::cos((3.14159265358979323846 *
                imin(step, total_steps)) / ((double) imax(1, total_steps)))));
            for (int k = 0; k < K; k++) {
                usage[k] *= 1.0 - alpha;
                if (bcnt[k] > 0) {
                    const double mass = usage[k] + alpha * bcnt[k];
                    const double w = (alpha * bcnt[k]) / mass;
                    ema_step(Y + (size_t) k * d, bsum + (size_t) k * d, last ? psum + (size_t) k * d : NULL,
                             (float) (1.0 / bcnt[k]), (float) w, d);
                    usage[k] = mass;
                    if (last) pcnt[k] += bcnt[k];
                }
            }
            step += 1;
            begin += bsz;
            if (step % 5 == 0) {
                // ---- revival: centroids with little mass split busy ones
                double total = 0;
                for (int k = 0; k < K; k++) total += usage[k];
                const double thr = 0.1 * total / K;
                int nsplit = 0;
                for (int k = 0; k < K; k++) {
                    if (usage[k] < thr) {
                        unused[nsplit] = k;
                        nsplit += 1;
                        keys[k] = -1e300;
                    } else {
                        // (drawn without replacement in proportion to the mass)
                        state += 0x9E3779B97F4A7C15ULL;
                        const double u = ((mix(state) >> 11) + 0.5) / 9007199254740992.0;
                        keys[k] = std::log(usage[k]) - std::log(-std::log(u));
                    }
                }
                nsplit = imin(nsplit, K - nsplit);
                for (int i = 0; i < nsplit; i++) {
                    int q = -1;
                    double best_key = -1e299;
                    for (int k = 0; k < K; k++) {
                        if (keys[k] > best_key) {
                            best_key = keys[k];
                            q = k;
                        }
                    }
                    if (q < 0) break;
                    keys[q] = -1e300;
                    const int k = unused[i];
                    // the two copies share the donor's place (told apart in
                    // one coordinate) and its mass
                    for (int j = 0; j < d; j++) Y[(size_t) k * d + j] = Y[(size_t) q * d + j];
                    Y[(size_t) k * d] = nextafterf(Y[(size_t) q * d], (float) 3e38);
                    usage[q] *= 0.5;
                    usage[k] = usage[q];
                }
            }
        }
    }
    // ---- every centroid: the mean of the cells the last pass gave it
    for (int k = 0; k < K; k++)
        if (pcnt[k] > 0)
            for (int j = 0; j < d; j++) Y[(size_t) k * d + j] = (float) (psum[(size_t) k * d + j] / pcnt[k]);
    return B;
}

// Harmony on the block-ordered arrays from `eh_prepare`; `Y` holds the
// k-means centroids on entry. Writes the corrected PCs to `out` in the
// original cell order (`out` may be the PCs themselves; they are
// read again in the last pass with `h16`). The first, penalty-free
// pass visits only the first `first_blocks` blocks.
int eh_run(int kl, const char* base, ptrdiff_t step, int dbl, const float* P, const uint16_t* Ph, float* Z,
           uint16_t* Zh, int h16, const int* order, const int* lab, float* Y, float* out, int N, int d, int K, int B,
           int bs, int max_iter, int n_clust, float tol, float theta, float tau, float alpha, float sigma,
           int first_blocks, int num_threads, int (*report)(int iteration, double objective), double* tm,
           int* iterations, int* converged) {
    // with `h16` the PCs and the normalised PCs live in Ph / Zh as float16 and
    // are converted a chunk at a time, in cache; the arithmetic is float32
    // either way, and the output is computed from the caller's own rows
    const int nblk = (int) (((long long) N + bs - 1) / bs), T = num_threads;
    // A block is cut into at most G groups of (nearly) equal size, of at least
    // 32 cells, each with its own sums, and a group into chunks of at most CH
    // cells; none of it depends on the number of threads. (The fewer groups, the
    // less to add up after a block; the more, the better shared among threads.)
    const int CH = 256;
    const int G = imax(1, imin(64, imin(N, bs) / 32));
    // kl: the kernels in use (see mm_dot). With them a thread's chunk of R has
    // its rows padded to Kp floats, so that they start on vector boundaries,
    // and so have the arrays that are added to or from those rows.
    const int Kp = kl ? gk_pad(kl, K) : K;
    const int asz = d * Kp;
    const float c = ((float) 2) / sigma, cinv = sigma / 2.0;
    int it = 0, conv = 0, final = 0, nonfinite = 0, ng = 1;
    double obj = 0, prev = 0, tl = omp_get_wtime(), tn;
    // starting a parallel region costs ~0.1 ms, more than the small loops over
    // (batches x clusters) take unless there are many batches
    const bool big = (long long) B * K > 30000;
    // (the penalty of a block is a vectorised loop: threads only pay off far later)
    const bool huge = (long long) B * K > 1000000;
    // Z is written with non-temporal stores when it is far too big for the cache anyway
    const bool stream = (long long) N * d * 4 > ((long long) 64 << 20);
    *iterations = 0;
    *converged = 0;

    Arrays arrays;
    float* O = arrays.zeros<float>((size_t) B * K);                    // [batch][cluster]
    float* Oblk = arrays.zeros<float>((size_t) nblk * B * K);          // [block][batch][cluster]
    float* Ocur = arrays.aligned((size_t) B * Kp);                     // the current block's counts
    float* Lg = arrays.aligned((size_t) B * Kp);
    float* Ysum = arrays.zeros<float>((size_t) K * d);
    float* Yblk = arrays.zeros<float>((size_t) nblk * K * d);          // [block][cluster][PC]
    float* Yacc = arrays.zeros<float>((size_t) G * asz);               // a group's sums R^T Z of a block
    float* Ynew = arrays.zeros<float>((size_t) G * asz);               // ... with the corrected Z
    float* Yt = arrays.aligned((size_t) d * Kp);
    float* Tt = arrays.zeros<float>((size_t) B * asz);                 // per batch, R^T P
    // (spare batches at the end, at least 8 floats: the AVX2 kernel reads up
    // to 7 floats past a row of W)
    float* W = arrays.zeros<float>((size_t) (B + 1 + 8 / (K * d)) * K * d);   // [batch][cluster][PC]
    float* icpt = arrays.zeros<float>((size_t) K * d);
    float* cs = arrays.zeros<float>(K);
    float* Nb = arrays.zeros<float>(B);
    float* Prb = arrays.zeros<float>(B);
    float* th = arrays.zeros<float>(B);
    double* acc = arrays.zeros<double>((size_t) G * 8);                // per-group k-means / entropy sums
    double* blkobj = arrays.zeros<double>((size_t) nblk * 2);
    int* counts = arrays.zeros<int>((size_t) nblk * B);
    // a thread's chunk of R (zeroed: the AVX2 kernels read the padding of its
    // rows), of Z, of the corrected Z and of P
    float* Rbuf = arrays.aligned((size_t) T * CH * Kp);
    float* Zbuf = arrays.raw<float>((size_t) T * CH * d);
    float* Z2buf = arrays.raw<float>((size_t) T * CH * d);
    float* Pbuf = arrays.raw<float>((size_t) T * CH * d);
    // Per-batch sums (counts, and R^T P on the pass that fits the correction).
    // A block is sorted by batch and a group's chunks are contiguous, so a
    // group meets its batches in order. Every batch but its first and its last
    // lies wholly inside its cells: the group adds that batch's sums to the
    // shared arrays itself when it moves on. Its first and last batch may be
    // shared with its neighbours: those two stay in the group's slots 0 and 1
    // and are added, in group order, after the block. So nothing is added by
    // two threads at once, and always in the same order.
    float* Oslot = arrays.aligned((size_t) G * 2 * Kp);
    float* Tslot = arrays.zeros<float>((size_t) G * 2 * asz);
    int* st = arrays.zeros<int>((size_t) G * 16);   // [g][0] first, [g][1] current batch
    if (!arrays.ok) return -1;

    // ---- batch sizes
    #pragma omp parallel for schedule(static) num_threads(T)
    for (int q = 0; q < nblk; q++)
        for (int i = q * bs, end = imin(N, q * bs + bs); i < end; i++) counts[(size_t) q * B + lab[i]] += 1;
    for (int b = 0; b < B; b++) {
        float tot = 0;
        for (int q = 0; q < nblk; q++) tot = tot + counts[(size_t) q * B + b];
        Nb[b] = tot;
        Prb[b] = tot / ((float) N);
        if (tau > 0) {
            const float a = tot / (K * tau);
            th[b] = theta * (((float) 1) - std::exp((-a) * a));
        } else {
            th[b] = theta;
        }
    }
    for (int i = 0; i < K; i++) {
        float* y = Y + (size_t) i * d;
        const float norm = inv_norm(sum_squares(y, d));
        for (int j = 0; j < d; j++) {
            y[j] = y[j] * norm;
            Yt[(size_t) j * Kp + i] = c * y[j];
        }
    }
    tn = omp_get_wtime(); tm[0] += tn - tl; tl = tn;

    // iteration 0: initial soft assignments from the k-means centroids (no
    // diversity penalty, Y fixed); then the Harmony iterations
    for (int iteration = 0; iteration <= max_iter; iteration++) {
        it = iteration;
        const int npass = it == 0 ? 1 : n_clust;
        const int nq = it == 0 ? imax(1, imin(first_blocks, nblk)) : nblk;
        for (int ci = 0; ci < npass; ci++) {
            // The correction is fitted on the pass before the last (`tpass`:
            // the sums R^T P are taken there) and applied in the last one,
            // to the soft assignments of that pass while they are in cache:
            // they are never stored.
            const bool last = it > 0 && ci == npass - 1;
            const bool tpass = it > 0 && ci == npass - 2;
            if (tpass) memset(Tt, 0, (size_t) B * asz * sizeof(float));
            for (int q = 0; q < nq; q++) {
                const int s0 = q * bs;
                const int e0 = imin(N, s0 + bs);
                float* Oq = Oblk + (size_t) q * B * K;
                float* Yq = Yblk + (size_t) q * K * d;
                // the block in ng groups of gs cells (the last one shorter), a
                // group in nch chunks of chs cells (its last one shorter)
                ng = imax(1, imin(G, (e0 - s0) / 32));
                const int gs = (e0 - s0 + ng - 1) / ng;   // (a block: far below 2**31)
                ng = (e0 - s0 + gs - 1) / gs;
                const int nch = (gs + CH - 1) / CH;
                const int chs = (gs + nch - 1) / nch;
                if (it > 0) {
                    // log diversity penalty for this block, from the counts
                    // without the block's own cells
                    // (batch by batch, along the rows of O)
                    for (int k = 0; k < K; k++) cs[k] = 0;
                    for (int b = 0; b < B; b++)
                        for (int k = 0; k < K; k++) {
                            const float o = O[(size_t) b * K + k] - Oq[(size_t) b * K + k];
                            cs[k] += ((float) 0) > o ? ((float) 0) : o;
                        }
                    #pragma omp parallel for schedule(static) num_threads(T) if(huge)
                    for (int b = 0; b < B; b++)
                        penalty_row(Lg + (size_t) b * Kp, O + (size_t) b * K, Oq + (size_t) b * K, cs, Prb[b], th[b], K);
                }
                memset(Ocur, 0, (size_t) B * Kp * sizeof(float));
                tn = omp_get_wtime(); tm[1] += tn - tl; tl = tn;
                #pragma omp parallel num_threads(T)
                {
                    const int t = omp_get_thread_num();
                    float* rb = Rbuf + (size_t) t * CH * Kp;
                    float* zb = Zbuf + (size_t) t * CH * d;
                    float* z2 = Z2buf + (size_t) t * CH * d;
                    float* pb = Pbuf + (size_t) t * CH * d;
                    // A group: a fixed run of chunks, summed into its own slots
                    // in order. Groups, unlike threads, do not depend on the
                    // number of threads, nor do the sums.
                    #pragma omp for schedule(dynamic)
                    for (int g = 0; g < ng; g++) {
                        float* Og = Oslot + (size_t) g * 2 * Kp;
                        float* Tg = Tslot + (size_t) g * 2 * asz;
                        int* sg = st + (size_t) g * 16;
                        double* ag = acc + (size_t) g * 8;
                        memset(Yacc + (size_t) g * asz, 0, (size_t) asz * sizeof(float));
                        if (last) memset(Ynew + (size_t) g * asz, 0, (size_t) asz * sizeof(float));
                        memset(Og, 0, (size_t) 2 * Kp * sizeof(float));
                        if (tpass) memset(Tg, 0, (size_t) 2 * asz * sizeof(float));
                        ag[0] = 0;
                        ag[1] = 0;
                        sg[0] = -1;
                        sg[1] = -1;
                        for (int ch = 0; ch < nch; ch++) {
                            const int s = s0 + g * gs + ch * chs;
                            const int e = imin(imin(e0, s0 + (g + 1) * gs), s + chs);
                            if (s >= e) break;
                            const int n = e - s;
                            const float* zp;
                            if (h16) {
                                half_to_float(zb, Zh + (size_t) s * d, (size_t) n * d);
                                zp = zb;
                            } else {
                                zp = Z + (size_t) s * d;
                            }
                            // the chunk of R: (2 / sigma) Z Y^T, then, batch by
                            // batch, in place to the soft assignments
                            mm_dot(kl, zp, n, d, K, Kp, c, Y, Yt, rb);
                            if (tpass && h16) half_to_float(pb, Ph + (size_t) s * d, (size_t) n * d);
                            float kms = 0;
                            float ens = 0;
                            int r0 = s;
                            while (r0 < e) {
                                const int bb = lab[r0];
                                int r1 = r0 + 1;
                                while (r1 < e && lab[r1] == bb) r1 = r1 + 1;
                                const int m = r1 - r0;
                                if (sg[0] < 0) {
                                    sg[0] = bb;
                                    sg[1] = bb;
                                } else if (bb != sg[1]) {
                                    const int cur = sg[1];
                                    if (cur != sg[0]) {
                                        // all of batch `cur` in this block was this
                                        // group's: its sums are complete
                                        float* op = Og + Kp;
                                        float* oc = Ocur + (size_t) cur * Kp;
                                        for (int j = 0; j < Kp; j++) {
                                            oc[j] += op[j];
                                            op[j] = 0;
                                        }
                                        if (tpass) {
                                            float* tp = Tg + asz;
                                            float* tc = Tt + (size_t) cur * asz;
                                            for (int j = 0; j < asz; j++) {
                                                tc[j] += tp[j];
                                                tp[j] = 0;
                                            }
                                        }
                                    }
                                    sg[1] = bb;
                                }
                                const int slot = bb == sg[0] ? 0 : 1;
                                float* op = Og + (size_t) slot * Kp;
                                float* rr = rb + (size_t) (r0 - s) * Kp;
                                if (kl) {
                                    gk_softmax(kl, rr, Kp, m, K, Lg + (size_t) bb * Kp, op, c, ag);
                                } else {
                                    const float* l = Lg + (size_t) bb * Kp;
                                    for (int i = 0; i < m; i++) {
                                        float* r = rr + (size_t) i * Kp;
                                        // exponents relative to the cell's largest one
                                        // (not to 2 / sigma): the largest term is exp(0),
                                        // so a row cannot underflow to all zeros when
                                        // sigma is small; the objective terms are the same
                                        float mx = r[0] + l[0];
                                        for (int j = 1; j < K; j++) {
                                            const float v = r[j] + l[j];
                                            mx = v > mx ? v : mx;
                                        }
                                        float norm = 0;
                                        float ks = 0;
                                        float es = 0;
                                        for (int j = 0; j < K; j++) {
                                            const float a = r[j] - mx + l[j];
                                            const float x = std::exp(a);
                                            norm = norm + x;
                                            ks = ks + x * (c - r[j]);
                                            es = es + x * a;
                                            r[j] = x;
                                        }
                                        const float inv = ((float) 1) / norm;
                                        kms = kms + ks * inv * cinv;
                                        ens = ens + es * inv - std::log(norm);
                                        for (int j = 0; j < K; j++) r[j] = r[j] * inv;
                                        for (int j = 0; j < K; j++) op[j] = op[j] + r[j];
                                    }
                                }
                                if (tpass) {
                                    const float* pp = h16 ? pb + (size_t) (r0 - s) * d : P + (size_t) r0 * d;
                                    mm_sum(kl, pp, rr, m, d, K, Kp, Tg + (size_t) slot * asz);
                                }
                                r0 = r1;
                            }
                            ag[0] += kms;
                            ag[1] += ens;
                            mm_sum(kl, zp, rb, n, d, K, Kp, Yacc + (size_t) g * asz);
                            if (last) {
                                // ---- the correction of this chunk: Z = P - R W[batch],
                                // from the caller's own rows if this is the result
                                if (!h16) {
                                    memcpy(z2, P + (size_t) s * d, (size_t) n * d * sizeof(float));
                                } else if (final) {
                                    for (int i = s; i < e; i++) {
                                        if (i + 8 < e) prefetch_row(base, step, dbl, order[i + 8], d);
                                        fetch_row(base, step, dbl, order[i], d, z2 + (size_t) (i - s) * d);
                                    }
                                } else {
                                    half_to_float(z2, Ph + (size_t) s * d, (size_t) n * d);
                                }
                                r0 = s;
                                while (r0 < e) {
                                    const int bb = lab[r0];
                                    int r1 = r0 + 1;
                                    while (r1 < e && lab[r1] == bb) r1 = r1 + 1;
                                    mm_apply(kl, z2 + (size_t) (r0 - s) * d, rb + (size_t) (r0 - s) * Kp, r1 - r0, d, K,
                                             Kp, W + (size_t) bb * K * d);
                                    r0 = r1;
                                }
                                if (final) {
                                    for (int i = s; i < e; i++)
                                        memcpy(out + (size_t) order[i] * d, z2 + (size_t) (i - s) * d,
                                               (size_t) d * sizeof(float));
                                } else {
                                    // normalised, it is the next iteration's Z; its
                                    // sums R^T Z start that iteration's clustering
                                    for (int i = 0; i < n; i++) {
                                        float* r = z2 + (size_t) i * d;
                                        float norm = 0;
                                        for (int j = 0; j < d; j++) norm = norm + r[j] * r[j];
                                        norm = inv_norm(norm);
                                        for (int j = 0; j < d; j++) r[j] = r[j] * norm;
                                    }
                                    if (h16) {
                                        // (summed as stored)
                                        float_to_half(Zh + (size_t) s * d, z2, (size_t) n * d);
                                        half_to_float(z2, Zh + (size_t) s * d, (size_t) n * d);
                                    }
                                    mm_sum(kl, z2, rb, n, d, K, Kp, Ynew + (size_t) g * asz);
                                    if (h16) {
                                    } else if (stream) {
                                        stream_copy(Z + (size_t) s * d, z2, (size_t) n * d);
                                    } else {
                                        memcpy(Z + (size_t) s * d, z2, (size_t) n * d * sizeof(float));
                                    }
                                }
                            }
                        }
                    }
                    // ---- fold the block into O (the groups' first and last
                    // batches first), Ysum and Y
                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; b++) {
                        float* oc = Ocur + (size_t) b * Kp;
                        for (int i = 0; i < ng; i++) {
                            int slot;
                            if (st[(size_t) i * 16] == b) slot = 0;
                            else if (st[(size_t) i * 16 + 1] == b) slot = 1;
                            else continue;
                            const float* os = Oslot + (size_t) i * 2 * Kp + (size_t) slot * Kp;
                            for (int j = 0; j < Kp; j++) oc[j] += os[j];
                            if (tpass) {
                                float* tc = Tt + (size_t) b * asz;
                                const float* ts = Tslot + (size_t) i * 2 * asz + (size_t) slot * asz;
                                for (int j = 0; j < asz; j++) tc[j] += ts[j];
                            }
                        }
                        for (int k = 0; k < K; k++) {
                            O[(size_t) b * K + k] += oc[k] - Oq[(size_t) b * K + k];
                            Oq[(size_t) b * K + k] = oc[k];
                        }
                    }
                    // the groups' sums R^T Z, added up into group 0's in group
                    // order, along the rows (contiguous; in parallel over the PCs)
                    #pragma omp for schedule(static)
                    for (int j = 0; j < d; j++) {
                        for (int i = 1; i < ng; i++) {
                            for (int k = 0; k < K; k++) Yacc[j * Kp + k] += Yacc[(size_t) i * asz + j * Kp + k];
                            if (last && !final)
                                for (int k = 0; k < K; k++) Ynew[j * Kp + k] += Ynew[(size_t) i * asz + j * Kp + k];
                        }
                    }
                    #pragma omp for schedule(static)
                    for (int k = 0; k < K; k++) {
                        for (int j = 0; j < d; j++) {
                            const float tot = Ysum[(size_t) k * d + j] + Yacc[j * Kp + k] - Yq[(size_t) k * d + j];
                            Yq[(size_t) k * d + j] += tot - Ysum[(size_t) k * d + j];
                            Ysum[(size_t) k * d + j] = tot;
                        }
                        if (it > 0) {
                            const float norm = inv_norm(sum_squares(Ysum + (size_t) k * d, d));
                            for (int j = 0; j < d; j++) {
                                Y[(size_t) k * d + j] = Ysum[(size_t) k * d + j] * norm;
                                Yt[(size_t) j * Kp + k] = c * Y[(size_t) k * d + j];
                            }
                        }
                        if (last && !final) {
                            // from here on the block stands for its corrected cells
                            for (int j = 0; j < d; j++) Yq[(size_t) k * d + j] = Ynew[j * Kp + k];
                        }
                    }
                }
                volatile double kmeans_sum = 0, entropy_sum = 0;
                for (int t = 0; t < ng; t++) {
                    kmeans_sum = kmeans_sum + acc[(size_t) t * 8];
                    entropy_sum = entropy_sum + acc[(size_t) t * 8 + 1];
                }
                blkobj[(size_t) q * 2] = kmeans_sum;
                blkobj[(size_t) q * 2 + 1] = entropy_sum;
                tn = omp_get_wtime(); tm[2] += tn - tl; tl = tn;
            }

            if (it == 0) {
                // the blocks not visited are taken to look like those that were
                // (every block is a random sample of the cells)
                const int ndone = imin(N, nq * bs);
                for (int q2 = nq; q2 < nblk; q2++) {
                    const float f = ((float) (imin(N, (q2 + 1) * bs) - q2 * bs)) / ((float) ndone);
                    for (int b = 0; b < B; b++)
                        for (int k = 0; k < K; k++)
                            Oblk[((size_t) q2 * B + b) * K + k] = O[(size_t) b * K + k] * f;
                    for (int k = 0; k < K; k++)
                        for (int j = 0; j < d; j++)
                            Yblk[((size_t) q2 * K + k) * d + j] = Ysum[(size_t) k * d + j] * f;
                    blkobj[(size_t) q2 * 2] = 0;
                    blkobj[(size_t) q2 * 2 + 1] = 0;
                    for (int q = 0; q < nq; q++) {
                        blkobj[(size_t) q2 * 2] += blkobj[(size_t) q * 2] * f;
                        blkobj[(size_t) q2 * 2 + 1] += blkobj[(size_t) q * 2 + 1] * f;
                    }
                }
                const float f = ((float) N) / ((float) ndone);
                for (int b = 0; b < B; b++)
                    for (int k = 0; k < K; k++) O[(size_t) b * K + k] *= f;
                for (int k = 0; k < K; k++) {
                    for (int j = 0; j < d; j++) Ysum[(size_t) k * d + j] *= f;
                    const float norm = inv_norm(sum_squares(Ysum + (size_t) k * d, d));
                    for (int j = 0; j < d; j++) {
                        Y[(size_t) k * d + j] = Ysum[(size_t) k * d + j] * norm;
                        Yt[(size_t) j * Kp + k] = c * Y[(size_t) k * d + j];
                    }
                }
            }

            // ---- the objective after this pass
            volatile double blocks = 0;
            for (int q = 0; q < nblk; q++)
                blocks = blocks + (2.0 * blkobj[(size_t) q * 2] + sigma * blkobj[(size_t) q * 2 + 1]);
            obj = blocks;
            for (int k = 0; k < K; k++) cs[k] = 0;
            for (int b = 0; b < B; b++)
                for (int k = 0; k < K; k++) cs[k] += O[(size_t) b * K + k];
            for (int b = 0; b < B; b++) obj = obj + (sigma * th[b]) * diversity_row(O + (size_t) b * K, cs, Prb[b], K);
            tn = omp_get_wtime(); tm[3] += tn - tl; tl = tn;
            if (!finite64(obj)) {
                // (a numerical failure: the caller raises rather than
                // return what is in `out`)
                nonfinite = 1;
                break;
            }
            if (!tpass) {
                // `prev`: after the initial assignment, then after each
                // iteration's last pass
                if (it == 0 || last) prev = obj;
                continue;
            }
            // ---- Converged? Asked here, one pass before the iteration's end,
            // because the last pass has to know whether it writes the result:
            // the objective after this pass against the one at the end of the
            // previous iteration.
            if (report && report(it, obj)) {
                nonfinite = 2;   // (asked to stop; left like a numerical failure, with its own status)
                break;
            }
            conv = (prev - obj) < (tol * std::abs(prev));
            final = conv || it == max_iter;
            // ---- the ridge fit, from this pass's sums: W[b] = R_b^T P_b ...
            #pragma omp parallel for schedule(static) num_threads(T) if(big)
            for (int b = 0; b < B; b++)
                for (int k = 0; k < K; k++)
                    for (int j = 0; j < d; j++) W[((size_t) b * K + k) * d + j] = Tt[(size_t) b * asz + j * Kp + k];
            #pragma omp parallel for schedule(static) num_threads(T) if(big)
            for (int k = 0; k < K; k++) {
                float* ic = icpt + (size_t) k * d;
                for (int j = 0; j < d; j++) ic[j] = 0;
                float norm = 0;
                for (int b = 0; b < B; b++) {
                    if (O[(size_t) b * K + k] >= ((float) 1e-5) * Nb[b]) {
                        const float lam = (alpha * Prb[b]) * cs[k];
                        const float f = lam / (O[(size_t) b * K + k] + lam);
                        norm = norm + f * O[(size_t) b * K + k];
                        const float* w = W + ((size_t) b * K + k) * d;
                        for (int j = 0; j < d; j++) ic[j] += f * w[j];
                    }
                }
                if (norm > 0) {
                    norm = ((float) 1) / norm;
                    for (int j = 0; j < d; j++) ic[j] *= norm;
                }
            }
            #pragma omp parallel for schedule(static) num_threads(T) if(big)
            for (int b = 0; b < B; b++) {
                for (int k = 0; k < K; k++) {
                    float* w = W + ((size_t) b * K + k) * d;
                    if (O[(size_t) b * K + k] < ((float) 1e-5) * Nb[b]) {
                        for (int j = 0; j < d; j++) w[j] = 0;
                    } else {
                        const float f = ((float) 1) / (O[(size_t) b * K + k] + (alpha * Prb[b]) * cs[k]);
                        for (int j = 0; j < d; j++) w[j] = f * (w[j] - O[(size_t) b * K + k] * icpt[(size_t) k * d + j]);
                    }
                }
            }
            tn = omp_get_wtime(); tm[4] += tn - tl; tl = tn;
        }

        if (nonfinite) break;
        if (it == 0) continue;
        if (final) break;
        // restart the clustering on the corrected Z: Ysum, Y from the block sums
        for (int k = 0; k < K; k++) {
            for (int j = 0; j < d; j++) {
                float tot = 0;
                for (int q = 0; q < nblk; q++) tot = tot + Yblk[((size_t) q * K + k) * d + j];
                Ysum[(size_t) k * d + j] = tot;
            }
            const float norm = inv_norm(sum_squares(Ysum + (size_t) k * d, d));
            for (int j = 0; j < d; j++) {
                Y[(size_t) k * d + j] = Ysum[(size_t) k * d + j] * norm;
                Yt[(size_t) j * Kp + k] = c * Y[(size_t) k * d + j];
            }
        }
    }
    *iterations = imin(it, max_iter);
    *converged = conv;
    return nonfinite;
}
