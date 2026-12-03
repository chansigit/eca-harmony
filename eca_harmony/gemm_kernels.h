// Hand-written kernels for the three matrix products of the Harmony loop:
// narrow matrices (a few dozen PCs, about 100 clusters) on which a general
// BLAS spends much of its time packing. Any shape is handled.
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
#pragma GCC diagnostic pop
#else
static inline int gk_level() { return 0; }
static inline int gk_pad(int, int K) { return K; }
static inline void gk_dot(int, const float*, long, int, const float*, int, float*, long, int) {}
static inline void gk_sum(int, const float*, const float*, long, long, int, int, float*, int) {}
static inline void gk_apply(int, float*, const float*, long, long, int, int, const float*, long) {}
#endif
#endif
