// Hand-written AVX-512 kernels for the three matrix products of the Harmony
// loop: narrow matrices (a few dozen PCs, about 100 clusters) on which a
// general BLAS spends much of its time packing. Any shape is handled.
//
// The functions are compiled for AVX-512 whatever the rest of the build
// targets, so one binary serves every x86-64 CPU: call them only when
// gk_have_avx512() says so, and use the BLAS otherwise.
#ifndef GEMM512_H
#define GEMM512_H
#include <stddef.h>
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define GK_AVAILABLE 1
#include <immintrin.h>
#define GK_T __attribute__((target("avx512f")))
static inline int gk_have_avx512() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") ? 1 : 0;
}

#define GK_V1(M, r) M(r, 0)
#define GK_V2(M, r) GK_V1(M, r) M(r, 1)
#define GK_V3(M, r) GK_V2(M, r) M(r, 2)
#define GK_V4(M, r) GK_V3(M, r) M(r, 3)
#define GK_V5(M, r) GK_V4(M, r) M(r, 4)
#define GK_V6(M, r) GK_V5(M, r) M(r, 5)
#define GK_V7(M, r) GK_V6(M, r) M(r, 6)
#define GK_R1(M) M(0)
#define GK_R2(M) GK_R1(M) M(1)
#define GK_R3(M) GK_R2(M) M(2)
#define GK_R4(M) GK_R3(M) M(3)
#define GK_R5(M) GK_R4(M) M(4)
#define GK_R6(M) GK_R5(M) M(5)
#define GK_R7(M) GK_R6(M) M(6)
#define GK_R8(M) GK_R7(M) M(7)
#define GK_CAT_(a, b, c) a##_##b##x##c
#define GK_CAT(a, b, c) GK_CAT_(a, b, c)
#define GK_FN(base) GK_CAT(base, GK_CB, GK_RB)
#define GK_LAST(v) ((v) == GK_CB - 1)

#define GK_ZERO(r, v) __m512 a##r##_##v = _mm512_setzero_ps();
#define GK_ROWZERO(r) GK_FORV(GK_ZERO, r)
#define GK_FMA(r, v) a##r##_##v = _mm512_fmadd_ps(b##r, x##v, a##r##_##v);
// The shared operand vectors x0, x1, ...: read from padded rows, or with the
// last one masked. gcc would otherwise read each from memory again in every
// multiply-add that uses it, and the loads then limit the speed; the empty
// asm statement makes it keep them in registers.
#if !defined(__clang__)
#define GK_KEEP(v) __asm__("" : "+v"(x##v));
#else
#define GK_KEEP(v)
#endif
#define GK_LOAD(p, v) __m512 x##v = _mm512_loadu_ps((p) + 16 * v); GK_KEEP(v)
#define GK_LOADM(p, v) __m512 x##v = GK_LAST(v) ? \
    _mm512_maskz_loadu_ps(tail, (p) + 16 * v) : _mm512_loadu_ps((p) + 16 * v); GK_KEEP(v)

#define GK_DOT_ROW(r) { __m512 b##r = _mm512_set1_ps(z[r * d + j]); GK_FORV(GK_FMA, r) }
#define GK_DOT_ST(r, v) if (GK_LAST(v)) _mm512_mask_storeu_ps(o##r + 16 * v, tail, a##r##_##v); \
    else _mm512_storeu_ps(o##r + 16 * v, a##r##_##v);
#define GK_DOT_STORE(r) { float* o##r = out + (i + r) * ldo; GK_FORV(GK_DOT_ST, r) }

#define GK_SUM_ROW(r) { __m512 b##r = _mm512_set1_ps(x[r]); GK_FORV(GK_FMA, r) }
#define GK_SUM_ST(r, v) _mm512_storeu_ps(o##r + 16 * v, \
    _mm512_add_ps(_mm512_loadu_ps(o##r + 16 * v), a##r##_##v));
#define GK_SUM_STORE(r) { float* o##r = At + (j + r) * (long) Kp; GK_FORV(GK_SUM_ST, r) }

#define GK_APPLY_ROW(r) { __m512 b##r = _mm512_set1_ps(rr[r * ldr + k]); GK_FORV(GK_FMA, r) }
#define GK_APPLY_ST(r, v) if (GK_LAST(v)) _mm512_mask_storeu_ps(o##r + 16 * v, tail, \
        _mm512_sub_ps(_mm512_maskz_loadu_ps(tail, o##r + 16 * v), a##r##_##v)); \
    else _mm512_storeu_ps(o##r + 16 * v, _mm512_sub_ps(_mm512_loadu_ps(o##r + 16 * v), a##r##_##v));
#define GK_APPLY_STORE(r) { float* o##r = Z + (i + r) * (long) d; GK_FORV(GK_APPLY_ST, r) }

// single rows (what is left after the full tiles)
#define GK_CB 1
#define GK_RB 1
#define GK_FORV GK_V1
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
#define GK_CB 2
#define GK_RB 1
#define GK_FORV GK_V2
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
#define GK_CB 3
#define GK_RB 1
#define GK_FORV GK_V3
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
#define GK_CB 4
#define GK_RB 1
#define GK_FORV GK_V4
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
#define GK_CB 5
#define GK_RB 1
#define GK_FORV GK_V5
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
#define GK_CB 6
#define GK_RB 1
#define GK_FORV GK_V6
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
#define GK_CB 7
#define GK_RB 1
#define GK_FORV GK_V7
#define GK_ROWS GK_R1
#include "gemm512_tile.inc"
// full tiles: the accumulators, the shared operands and one broadcast fit
// in the 32 registers
#define GK_CB 1
#define GK_RB 8
#define GK_FORV GK_V1
#define GK_ROWS GK_R8
#include "gemm512_tile.inc"
#define GK_CB 2
#define GK_RB 8
#define GK_FORV GK_V2
#define GK_ROWS GK_R8
#include "gemm512_tile.inc"
#define GK_CB 3
#define GK_RB 7
#define GK_FORV GK_V3
#define GK_ROWS GK_R7
#include "gemm512_tile.inc"
#define GK_CB 4
#define GK_RB 6
#define GK_FORV GK_V4
#define GK_ROWS GK_R6
#include "gemm512_tile.inc"
#define GK_CB 5
#define GK_RB 4
#define GK_FORV GK_V5
#define GK_ROWS GK_R4
#include "gemm512_tile.inc"
#define GK_CB 6
#define GK_RB 4
#define GK_FORV GK_V6
#define GK_ROWS GK_R4
#include "gemm512_tile.inc"
#define GK_CB 7
#define GK_RB 3
#define GK_FORV GK_V7
#define GK_ROWS GK_R3
#include "gemm512_tile.inc"

static inline __mmask16 gk_tail(int total, int v_last) {
    int rem = total - v_last * 16;
    return rem >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << rem) - 1);
}

// out[n, K] = Z[n, d] . Yt[d, Kp] (rows of out ldo floats apart). Yt is the
// (scaled) transpose of the centroids, its rows padded with zeros to
// Kp = 16 * ceil(K / 16) floats; best aligned to 64 bytes
GK_T static void gk_dot(const float* Z, long n, int d, const float* Yt, int Kp,
                        float* out, long ldo, int K) {
    int nv = (K + 15) / 16;
    for (int v0 = 0; v0 < nv; v0 += 7) {
        int cb = nv - v0 < 7 ? nv - v0 : 7;
        __mmask16 tail = gk_tail(K, v0 + cb - 1);
        const float* y = Yt + v0 * 16;
        float* o = out + v0 * 16;
        long i = 0;
#define GK_GO(F1, F2) i = F1(Z, n, d, y, Kp, o, ldo, tail); \
        F2(Z + i * d, n - i, d, y, Kp, o + i * ldo, ldo, tail);
        switch (cb) {
        case 1: GK_GO(gk_dot_1x8, gk_dot_1x1) break;
        case 2: GK_GO(gk_dot_2x8, gk_dot_2x1) break;
        case 3: GK_GO(gk_dot_3x7, gk_dot_3x1) break;
        case 4: GK_GO(gk_dot_4x6, gk_dot_4x1) break;
        case 5: GK_GO(gk_dot_5x4, gk_dot_5x1) break;
        case 6: GK_GO(gk_dot_6x4, gk_dot_6x1) break;
        default: GK_GO(gk_dot_7x3, gk_dot_7x1) break;
        }
#undef GK_GO
    }
}

// At[d, Kp] += X[n, d]^T . R[n, K] (rows of R ldr floats apart): the sums
// R^T X, transposed, rows padded to Kp. Done GK_NB cells at a time, which stay
// in the first-level cache over the passes that the tiles make. Faster when
// the rows of R are aligned to 64 bytes (ldr = Kp)
#define GK_NB 48
GK_T static void gk_sum(const float* X, const float* R, long ldr, long n, int d, int K,
                        float* At, int Kp) {
    int nv = (K + 15) / 16;
    for (long i0 = 0; i0 < n; i0 += GK_NB) {
        long m = n - i0 < GK_NB ? n - i0 : GK_NB;
        const float* Xb = X + i0 * d;
        for (int v0 = 0; v0 < nv; v0 += 7) {
            int cb = nv - v0 < 7 ? nv - v0 : 7;
            __mmask16 tail = gk_tail(K, v0 + cb - 1);
            const float* r = R + i0 * ldr + v0 * 16;
            float* a = At + v0 * 16;
            int j = 0;
#define GK_GO(F1, F2) j = F1(Xb, r, ldr, m, d, d, a, Kp, tail); \
            F2(Xb + j, r, ldr, m, d, d - j, a + j * (long) Kp, Kp, tail);
            switch (cb) {
                case 1: GK_GO(gk_sum_1x8, gk_sum_1x1) break;
                case 2: GK_GO(gk_sum_2x8, gk_sum_2x1) break;
                case 3: GK_GO(gk_sum_3x7, gk_sum_3x1) break;
                case 4: GK_GO(gk_sum_4x6, gk_sum_4x1) break;
                case 5: GK_GO(gk_sum_5x4, gk_sum_5x1) break;
                case 6: GK_GO(gk_sum_6x4, gk_sum_6x1) break;
                default: GK_GO(gk_sum_7x3, gk_sum_7x1) break;
            }
#undef GK_GO
        }
    }
}

// Z[n, d] -= R[n, K] . W[K, d] (rows of R ldr floats apart, of W ldw)
GK_T static void gk_apply(float* Z, const float* R, long ldr, long n, int d, int K,
                          const float* W, long ldw) {
    int nv = (d + 15) / 16;
    for (int v0 = 0; v0 < nv; v0 += 4) {
        int cb = nv - v0 < 4 ? nv - v0 : 4;
        __mmask16 tail = gk_tail(d, v0 + cb - 1);
        const float* w = W + v0 * 16;
        float* z = Z + v0 * 16;
        long i = 0;
#define GK_GO(F1, F2) i = F1(z, R, ldr, n, d, K, w, ldw, tail); \
        F2(z + i * d, R + i * ldr, ldr, n - i, d, K, w, ldw, tail);
        switch (cb) {
        case 1: GK_GO(gk_apply_1x8, gk_apply_1x1) break;
        case 2: GK_GO(gk_apply_2x8, gk_apply_2x1) break;
        case 3: GK_GO(gk_apply_3x7, gk_apply_3x1) break;
        default: GK_GO(gk_apply_4x6, gk_apply_4x1) break;
        }
#undef GK_GO
    }
}
#else
#define GK_AVAILABLE 0
static inline int gk_have_avx512() { return 0; }
static inline void gk_dot(const float*, long, int, const float*, int, float*, long, int) {}
static inline void gk_sum(const float*, const float*, long, long, int, int, float*, int) {}
static inline void gk_apply(float*, const float*, long, long, int, int, const float*, long) {}
#endif
#endif
