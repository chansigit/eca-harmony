// Hand-written kernels for the inner loop of Harmony: its three matrix
// products (narrow matrices, a few dozen PCs by about 100 clusters, on which a
// general BLAS spends much of its time packing), and the softmax that turns
// one of them into soft assignments. Any shape is handled.
//
// There is an AVX-512 and an AVX2 (+FMA) version of each, compiled for that
// instruction set whatever the rest of the build targets, so one binary serves
// every x86-64 CPU: gk_level() says which the CPU can run (2, 1, or 0 for
// neither: use the BLAS), and the callers pass that level back in.
#ifndef GEMM_KERNELS_H
#define GEMM_KERNELS_H
#include <stddef.h>
#if defined(__linux__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <stdint.h>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpsabi"
static inline int gk_level() {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return 1;
    return 0;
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
#define GK_R9(M) GK_R8(M) M(8)
#define GK_R10(M) GK_R9(M) M(9)
#define GK_R11(M) GK_R10(M) M(10)
#define GK_R12(M) GK_R11(M) M(11)
#define GK_PASTE_(a, b) a##b
#define GK_PASTE(a, b) GK_PASTE_(a, b)
#define GK_CAT4_(p, base, cb, rb) p##base##_##cb##x##rb
#define GK_CAT4(p, base, cb, rb) GK_CAT4_(p, base, cb, rb)
#define GK_FN(base) GK_CAT4(GK_PFX, base, GK_CB, GK_RB)
#define GK_DRV(base) GK_PASTE(GK_PFX, base)
#define GK_LAST(v) ((v) == GK_CB - 1)

#define GK_ZERO(r, v) GK_VEC a##r##_##v = GK_VZERO();
#define GK_ROWZERO(r) GK_FORV(GK_ZERO, r)
#define GK_FMA(r, v) a##r##_##v = GK_VFMA(b##r, x##v, a##r##_##v);
// The shared operand vectors x0, x1, ...: read from padded rows, or with the
// last one masked. gcc would otherwise read each from memory again in every
// multiply-add that uses it, and the loads then limit the speed; the empty
// asm statement makes it keep them in registers.
#if !defined(__clang__)
#define GK_KEEP(v) __asm__("" : GK_REGS(x##v));
#else
#define GK_KEEP(v)
#endif
#define GK_LOAD(p, v) GK_VEC x##v = GK_VLOAD((p) + GK_W * v); GK_KEEP(v)
#define GK_LOADM(p, v) GK_VEC x##v = GK_LAST(v) ? \
    GK_VMLOAD(tail, (p) + GK_W * v) : GK_VLOAD((p) + GK_W * v); GK_KEEP(v)

#define GK_DOT_ROW(r) { GK_VEC b##r = GK_VSET1(z[r * d + j]); GK_FORV(GK_FMA, r) }
#define GK_DOT_ST(r, v) if (GK_LAST(v)) GK_VMSTORE(o##r + GK_W * v, tail, a##r##_##v); \
    else GK_VSTORE(o##r + GK_W * v, a##r##_##v);
#define GK_DOT_STORE(r) { float* o##r = out + (i + r) * ldo; GK_FORV(GK_DOT_ST, r) }

#define GK_SUM_ROW(r) { GK_VEC b##r = GK_VSET1(x[r]); GK_FORV(GK_FMA, r) }
#define GK_SUM_ST(r, v) GK_VSTORE(o##r + GK_W * v, \
    GK_VADD(GK_VLOAD(o##r + GK_W * v), a##r##_##v));
#define GK_SUM_STORE(r) { float* o##r = At + (j + r) * (long) Kp; GK_FORV(GK_SUM_ST, r) }

#define GK_APPLY_ROW(r) { GK_VEC b##r = GK_VSET1(rr[r * ldr + k]); GK_FORV(GK_FMA, r) }
#define GK_APPLY_ST(r, v) if (GK_LAST(v)) GK_VMSTORE(o##r + GK_W * v, tail, \
        GK_VSUB(GK_VMLOAD_Z(tail, o##r + GK_W * v), a##r##_##v)); \
    else GK_VSTORE(o##r + GK_W * v, GK_VSUB(GK_VLOAD(o##r + GK_W * v), a##r##_##v));
#define GK_APPLY_STORE(r) { float* o##r = Z + (i + r) * (long) d; GK_FORV(GK_APPLY_ST, r) }

#define GK_NB 48
// Denormal numbers are treated as zero inside the kernels (and the caller's
// setting restored on the way out). Soft assignments are full of them, and
// each multiply-add that meets one otherwise takes a microcode assist: that
// made the AVX2 kernels 1.6x slower on one of the real datasets.
#define GK_FLUSH_ON unsigned int gk_csr = _mm_getcsr(); _mm_setcsr(gk_csr | 0x8040);
#define GK_FLUSH_OFF _mm_setcsr(gk_csr);

// exp(x), to about one unit in the last place, for x <= 88. Below about -87
// the result is the smallest normal number (AVX2) or underflows towards zero
// (AVX-512); the callers run with flush-to-zero on, so nothing denormal comes
// out of it.
#define GK_EXP_BODY(V, SET1, MUL, FMA, FNMA, ADD, ROUND) \
    V n = ROUND(MUL(x, SET1(1.44269504088896341f))); \
    V r = FNMA(n, SET1(0.693145751953125f), x); \
    r = FNMA(n, SET1(1.428606765330187045e-06f), r); \
    V r2 = MUL(r, r); \
    V p01 = FMA(SET1(1.9875691500e-4f), r, SET1(1.3981999507e-3f)); \
    V p23 = FMA(SET1(8.3334519073e-3f), r, SET1(4.1665795894e-2f)); \
    V p45 = FMA(SET1(1.6666665459e-1f), r, SET1(5.0000001201e-1f)); \
    V p = FMA(p01, MUL(r2, r2), FMA(p23, r2, p45)); \
    p = FMA(p, r2, ADD(r, SET1(1.0f)));
#define GK_ROUND512(a) _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
#define GK_ROUND256(a) _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)
__attribute__((target("avx512f"))) static inline __m512 gk512_exp(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-100.0f));
    GK_EXP_BODY(__m512, _mm512_set1_ps, _mm512_mul_ps, _mm512_fmadd_ps, _mm512_fnmadd_ps,
                _mm512_add_ps, GK_ROUND512)
    return _mm512_scalef_ps(p, n);
}
__attribute__((target("avx2,fma"))) static inline __m256 gk256_exp(__m256 x) {
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    GK_EXP_BODY(__m256, _mm256_set1_ps, _mm256_mul_ps, _mm256_fmadd_ps, _mm256_fnmadd_ps,
                _mm256_add_ps, GK_ROUND256)
    // 2^n, n >= -126, built from its exponent bits
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}
__attribute__((target("avx2,fma"))) static inline float gk256_hmax(__m256 v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_shuffle_ps(a, a, 1)));
}
__attribute__((target("avx2,fma"))) static inline float gk256_hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

// ---- AVX-512: 32 registers of 16 floats. A full tile is about 28
// accumulators plus the shared operands and one broadcast
#define GK_PFX gk512_
#define GK_T __attribute__((target("avx512f")))
#define GK_W 16
#define GK_VEC __m512
#define GK_MASK __mmask16
#define GK_REGS(x) "+v"(x)
#define GK_VZERO() _mm512_setzero_ps()
#define GK_VSET1(x) _mm512_set1_ps(x)
#define GK_VFMA(a, b, c) _mm512_fmadd_ps(a, b, c)
#define GK_VLOAD(p) _mm512_loadu_ps(p)
#define GK_VSTORE(p, v) _mm512_storeu_ps(p, v)
#define GK_VMLOAD(m, p) _mm512_maskz_loadu_ps(m, p)
#define GK_VMLOAD_Z(m, p) _mm512_maskz_loadu_ps(m, p)
#define GK_VMSTORE(p, m, v) _mm512_mask_storeu_ps(p, m, v)
#define GK_VADD(a, b) _mm512_add_ps(a, b)
#define GK_VSUB(a, b) _mm512_sub_ps(a, b)
#define GK_TAIL(rem) ((rem) >= 16 ? (__mmask16) 0xFFFF : (__mmask16) ((1u << (rem)) - 1))
#define GK_VMAX(a, b) _mm512_max_ps(a, b)
#define GK_VMUL(a, b) _mm512_mul_ps(a, b)
#define GK_VEXP(a) gk512_exp(a)
#define GK_HMAX(a) _mm512_reduce_max_ps(a)
#define GK_HSUM(a) _mm512_reduce_add_ps(a)
// `a` in the lanes of the tail mask, `b` / zero in the others
#define GK_TAIL_SEL(m, a, b) _mm512_mask_blend_ps(m, b, a)
#define GK_TAIL_ZERO(m, a) _mm512_maskz_mov_ps(m, a)
#define GK_MAXK 7
#define GK_MAXD 4
#define GK_F1 8
#define GK_F2 8
#define GK_F3 7
#define GK_F4 6
#define GK_F5 4
#define GK_F6 4
#define GK_F7 3
#include "gemm_isa.inc"
#undef GK_PFX
#undef GK_T
#undef GK_W
#undef GK_VEC
#undef GK_MASK
#undef GK_REGS
#undef GK_VZERO
#undef GK_VSET1
#undef GK_VFMA
#undef GK_VLOAD
#undef GK_VSTORE
#undef GK_VMLOAD
#undef GK_VMLOAD_Z
#undef GK_VMSTORE
#undef GK_VADD
#undef GK_VSUB
#undef GK_TAIL
#undef GK_VMAX
#undef GK_VMUL
#undef GK_VEXP
#undef GK_HMAX
#undef GK_HSUM
#undef GK_TAIL_SEL
#undef GK_TAIL_ZERO
#undef GK_MAXK
#undef GK_MAXD
#undef GK_F1
#undef GK_F2
#undef GK_F3
#undef GK_F4
#undef GK_F5
#undef GK_F6
#undef GK_F7

// ---- AVX2 + FMA: 16 registers of 8 floats. A full tile is 12 accumulators
// plus the shared operands and one broadcast
static const int32_t gk256_masks[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};
#define GK_PFX gk256_
#define GK_T __attribute__((target("avx2,fma")))
#define GK_W 8
#define GK_VEC __m256
#define GK_MASK __m256i
#define GK_REGS(x) "+x"(x)
#define GK_VZERO() _mm256_setzero_ps()
#define GK_VSET1(x) _mm256_set1_ps(x)
#define GK_VFMA(a, b, c) _mm256_fmadd_ps(a, b, c)
// (vlddqu: gcc's default tuning splits an unaligned vmovups load in two)
#define GK_VLOAD(p) _mm256_castsi256_ps(_mm256_lddqu_si256((const __m256i*) (p)))
#define GK_VSTORE(p, v) _mm256_storeu_ps(p, v)
// No masked loads in the inner loops: there is no register to spare for the
// mask. The last vector of a row of R or W is read whole instead, so up to 7
// floats past the end of the row; what they contribute lands in columns that
// are never stored. The caller keeps that much readable after the last row.
#define GK_VMLOAD(m, p) GK_VLOAD(p)
#define GK_VMLOAD_Z(m, p) _mm256_maskload_ps(p, m)
#define GK_VMSTORE(p, m, v) _mm256_maskstore_ps(p, m, v)
#define GK_VADD(a, b) _mm256_add_ps(a, b)
#define GK_VSUB(a, b) _mm256_sub_ps(a, b)
#define GK_TAIL(rem) _mm256_loadu_si256((const __m256i*) (gk256_masks + ((rem) >= 8 ? 0 : 8 - (rem))))
#define GK_VMAX(a, b) _mm256_max_ps(a, b)
#define GK_VMUL(a, b) _mm256_mul_ps(a, b)
#define GK_VEXP(a) gk256_exp(a)
#define GK_HMAX(a) gk256_hmax(a)
#define GK_HSUM(a) gk256_hsum(a)
#define GK_TAIL_SEL(m, a, b) _mm256_blendv_ps(b, a, _mm256_castsi256_ps(m))
#define GK_TAIL_ZERO(m, a) _mm256_and_ps(a, _mm256_castsi256_ps(m))
#define GK_MAXK 3
#define GK_MAXD 3
#define GK_F1 12
#define GK_F2 6
#define GK_F3 4
#include "gemm_isa.inc"

static inline int gk_pad(int level, int K) { return level == 2 ? (K + 15) / 16 * 16 : (K + 7) / 8 * 8; }
static inline void gk_dot(int level, const float* Z, long n, int d, const float* Yt, int Kp,
                          float* out, long ldo, int K) {
    if (level == 2) gk512_dot(Z, n, d, Yt, Kp, out, ldo, K);
    else gk256_dot(Z, n, d, Yt, Kp, out, ldo, K);
}
static inline void gk_sum(int level, const float* X, const float* R, long ldr, long n, int d,
                          int K, float* At, int Kp) {
    if (level == 2) gk512_sum(X, R, ldr, n, d, K, At, Kp);
    else gk256_sum(X, R, ldr, n, d, K, At, Kp);
}
static inline void gk_apply(int level, float* Z, const float* R, long ldr, long n, int d, int K,
                            const float* W, long ldw) {
    if (level == 2) gk512_apply(Z, R, ldr, n, d, K, W, ldw);
    else gk256_apply(Z, R, ldr, n, d, K, W, ldw);
}
static inline void gk_softmax(int level, float* R, long ld, long n, int K, const float* L,
                              float* counts, float c, double* acc) {
    if (level == 2) gk512_softmax(R, ld, n, K, L, counts, c, acc);
    else gk256_softmax(R, ld, n, K, L, counts, c, acc);
}
#pragma GCC diagnostic pop
#else
static inline int gk_level() { return 0; }
static inline int gk_pad(int, int K) { return K; }
static inline void gk_dot(int, const float*, long, int, const float*, int, float*, long, int) {}
static inline void gk_sum(int, const float*, const float*, long, long, int, int, float*, int) {}
static inline void gk_apply(int, float*, const float*, long, long, int, int, const float*, long) {}
static inline void gk_softmax(int, float*, long, long, int, const float*, float*, float, double*) {}
#endif
#endif
