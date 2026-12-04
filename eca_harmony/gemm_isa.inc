// The three kernels in one instruction set. Included by gemm_kernels.h with
// the vector operations (GK_V...), the function prefix GK_PFX, and the tile
// shapes set: GK_MAXK / GK_MAXD vectors at most along the clusters / the PCs,
// and GK_F<cb> rows in a full tile of <cb> vectors.

// single rows (what is left after the full tiles), then the full tiles
#define GK_CB 1
#define GK_RB 1
#define GK_FORV GK_V1
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 1
#define GK_RB GK_F1
#define GK_FORV GK_V1
#define GK_ROWS GK_PASTE(GK_R, GK_F1)
#include "gemm_tile.inc"
#define GK_CB 2
#define GK_RB 1
#define GK_FORV GK_V2
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 2
#define GK_RB GK_F2
#define GK_FORV GK_V2
#define GK_ROWS GK_PASTE(GK_R, GK_F2)
#include "gemm_tile.inc"
#define GK_CB 3
#define GK_RB 1
#define GK_FORV GK_V3
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 3
#define GK_RB GK_F3
#define GK_FORV GK_V3
#define GK_ROWS GK_PASTE(GK_R, GK_F3)
#include "gemm_tile.inc"
#if GK_MAXK >= 4
#define GK_CB 4
#define GK_RB 1
#define GK_FORV GK_V4
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 4
#define GK_RB GK_F4
#define GK_FORV GK_V4
#define GK_ROWS GK_PASTE(GK_R, GK_F4)
#include "gemm_tile.inc"
#define GK_CB 5
#define GK_RB 1
#define GK_FORV GK_V5
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 5
#define GK_RB GK_F5
#define GK_FORV GK_V5
#define GK_ROWS GK_PASTE(GK_R, GK_F5)
#include "gemm_tile.inc"
#define GK_CB 6
#define GK_RB 1
#define GK_FORV GK_V6
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 6
#define GK_RB GK_F6
#define GK_FORV GK_V6
#define GK_ROWS GK_PASTE(GK_R, GK_F6)
#include "gemm_tile.inc"
#define GK_CB 7
#define GK_RB 1
#define GK_FORV GK_V7
#define GK_ROWS GK_R1
#include "gemm_tile.inc"
#define GK_CB 7
#define GK_RB GK_F7
#define GK_FORV GK_V7
#define GK_ROWS GK_PASTE(GK_R, GK_F7)
#include "gemm_tile.inc"
#endif

#define GK_FULL(base, cb) GK_CAT4(GK_PFX, base, cb, GK_F##cb)
#define GK_ONE(base, cb) GK_CAT4(GK_PFX, base, cb, 1)
#define GK_CASES(base) \
    case 1: GK_GO(GK_FULL(base, 1), GK_ONE(base, 1)) break; \
    case 2: GK_GO(GK_FULL(base, 2), GK_ONE(base, 2)) break; \
    GK_CASES_WIDE(base)
#if GK_MAXK >= 4
#define GK_CASES_WIDE(base) \
    case 3: GK_GO(GK_FULL(base, 3), GK_ONE(base, 3)) break; \
    case 4: GK_GO(GK_FULL(base, 4), GK_ONE(base, 4)) break; \
    case 5: GK_GO(GK_FULL(base, 5), GK_ONE(base, 5)) break; \
    case 6: GK_GO(GK_FULL(base, 6), GK_ONE(base, 6)) break; \
    default: GK_GO(GK_FULL(base, 7), GK_ONE(base, 7)) break;
#else
#define GK_CASES_WIDE(base) \
    default: GK_GO(GK_FULL(base, 3), GK_ONE(base, 3)) break;
#endif

// out[n, K] = Z[n, d] . Yt[d, Kp] (rows of out ldo floats apart). Yt is the
// (scaled) transpose of the centroids, its rows padded with zeros to Kp, a
// multiple of the vector width; best aligned to 64 bytes
GK_T static void GK_DRV(dot)(const float* Z, long n, int d, const float* Yt, int Kp,
                             float* out, long ldo, int K) {
    GK_FLUSH_ON
    int nv = (K + GK_W - 1) / GK_W;
    for (int v0 = 0; v0 < nv; v0 += GK_MAXK) {
        int cb = nv - v0 < GK_MAXK ? nv - v0 : GK_MAXK;
        GK_MASK tail = GK_TAIL(K - (v0 + cb - 1) * GK_W);
        const float* y = Yt + v0 * GK_W;
        float* o = out + v0 * GK_W;
        long i = 0;
#define GK_GO(F1, F2) i = F1(Z, n, d, y, Kp, o, ldo, tail); \
        F2(Z + i * d, n - i, d, y, Kp, o + i * ldo, ldo, tail);
        switch (cb) { GK_CASES(dot) }
#undef GK_GO
    }
    GK_FLUSH_OFF
}

// At[d, Kp] += X[n, d]^T . R[n, K] (rows of R ldr floats apart): the sums
// R^T X, transposed, rows padded to Kp. Done GK_NB cells at a time, which stay
// in the first-level cache over the passes that the tiles make. Faster when
// the rows of R start on vector boundaries (ldr = Kp, aligned buffer)
GK_T static void GK_DRV(sum)(const float* X, const float* R, long ldr, long n, int d,
                             int K, float* At, int Kp) {
    GK_FLUSH_ON
    int nv = (K + GK_W - 1) / GK_W;
    for (long i0 = 0; i0 < n; i0 += GK_NB) {
        long m = n - i0 < GK_NB ? n - i0 : GK_NB;
        const float* Xb = X + i0 * d;
        for (int v0 = 0; v0 < nv; v0 += GK_MAXK) {
            int cb = nv - v0 < GK_MAXK ? nv - v0 : GK_MAXK;
            GK_MASK tail = GK_TAIL(K - (v0 + cb - 1) * GK_W);
            const float* r = R + i0 * ldr + v0 * GK_W;
            float* a = At + v0 * GK_W;
            int j = 0;
#define GK_GO(F1, F2) j = F1(Xb, r, ldr, m, d, d, a, Kp, tail); \
            F2(Xb + j, r, ldr, m, d, d - j, a + j * (long) Kp, Kp, tail);
            switch (cb) { GK_CASES(sum) }
#undef GK_GO
        }
    }
    GK_FLUSH_OFF
}

// Z[n, d] -= R[n, K] . W[K, d] (rows of R ldr floats apart, of W ldw)
GK_T static void GK_DRV(apply)(float* Z, const float* R, long ldr, long n, int d, int K,
                               const float* W, long ldw) {
    GK_FLUSH_ON
    int nv = (d + GK_W - 1) / GK_W;
    for (int v0 = 0; v0 < nv; v0 += GK_MAXD) {
        int cb = nv - v0 < GK_MAXD ? nv - v0 : GK_MAXD;
        GK_MASK tail = GK_TAIL(d - (v0 + cb - 1) * GK_W);
        const float* w = W + v0 * GK_W;
        float* z = Z + v0 * GK_W;
        long i = 0;
#define GK_GO(F1, F2) i = F1(z, R, ldr, n, d, K, w, ldw, tail); \
        F2(z + i * d, R + i * ldr, ldr, n - i, d, K, w, ldw, tail);
        switch (cb) {
            case 1: GK_GO(GK_FULL(apply, 1), GK_ONE(apply, 1)) break;
            case 2: GK_GO(GK_FULL(apply, 2), GK_ONE(apply, 2)) break;
#if GK_MAXD >= 4
            case 3: GK_GO(GK_FULL(apply, 3), GK_ONE(apply, 3)) break;
            default: GK_GO(GK_FULL(apply, 4), GK_ONE(apply, 4)) break;
#else
            default: GK_GO(GK_FULL(apply, 3), GK_ONE(apply, 3)) break;
#endif
        }
#undef GK_GO
    }
    GK_FLUSH_OFF
}

// Soft assignments of n cells of one batch, in place. On entry the rows of R
// (ld floats apart, padded with anything to a multiple of the vector width)
// hold (2 / sigma) z.y; on exit, exp(. + L - their maximum) normalised to sum
// 1, with zeros in the padding. L (the batch's log diversity penalty) and
// `counts` (which gets the column sums of the new rows added) are padded like
// the rows. Adds the cells' k-means and entropy terms of the objective to
// acc[0] and acc[1].
// The exponents are taken relative to the row's largest, so that the largest
// term is exp(0) and a row cannot underflow to all zeros when sigma is small.
// Done in three stages over groups of GK_SG cells: a cell's work is one long
// dependency chain (maximum, exp, sum, divide), and staged like this the
// chains of neighbouring cells overlap in the out-of-order window.
#define GK_SG 16
GK_T static void GK_DRV(softmax)(float* R, long ld, long n, int K, const float* L,
                                 float* counts, float c, double* acc) {
    const int nv = (K + GK_W - 1) / GK_W;
    const float cinv = 1 / c;
    const GK_MASK tail = GK_TAIL(K - (nv - 1) * GK_W);
    const GK_VEC cv = GK_VSET1(c), low = GK_VSET1(-1e30f);
    double kms = 0, ens = 0;
    float mxs[GK_SG], nrs[GK_SG], invs[GK_SG], kss[GK_SG], ess[GK_SG];
    GK_FLUSH_ON
    for (long i0 = 0; i0 < n; i0 += GK_SG) {
        const int g = (int) (n - i0 < GK_SG ? n - i0 : GK_SG);
        for (int i = 0; i < g; i++) {           // a = r + l, in place, and its maximum
            float* r = R + (i0 + i) * ld;
            GK_VEC mx = low;
            for (int v = 0; v < nv; v++) {
                GK_VEC a = GK_VADD(GK_VLOAD(r + GK_W * v), GK_VLOAD(L + GK_W * v));
                if (v == nv - 1) a = GK_TAIL_SEL(tail, a, low);
                GK_VSTORE(r + GK_W * v, a);
                mx = GK_VMAX(mx, a);
            }
            mxs[i] = GK_HMAX(mx);
        }
        for (int i = 0; i < g; i++) {           // x = exp(a - max), and the row's sums
            float* r = R + (i0 + i) * ld;
            const GK_VEC m = GK_VSET1(mxs[i]);
            GK_VEC n0 = GK_VZERO(), n1 = GK_VZERO(), ks = GK_VZERO(), es = GK_VZERO();
            for (int v = 0; v < nv; v++) {
                const GK_VEC a = GK_VLOAD(r + GK_W * v);
                const GK_VEC am = GK_VSUB(a, m);
                GK_VEC x = GK_VEXP(am);
                if (v == nv - 1) x = GK_TAIL_ZERO(tail, x);
                if (v & 1) n1 = GK_VADD(n1, x); else n0 = GK_VADD(n0, x);
                // k-means term x (c - r), with c - r = c + l - a; entropy term x (a - max)
                ks = GK_VFMA(x, GK_VSUB(GK_VADD(cv, GK_VLOAD(L + GK_W * v)), a), ks);
                es = GK_VFMA(x, am, es);
                GK_VSTORE(r + GK_W * v, x);
            }
            nrs[i] = GK_HSUM(GK_VADD(n0, n1));
            kss[i] = GK_HSUM(ks);
            ess[i] = GK_HSUM(es);
        }
        for (int i = 0; i < g; i++) invs[i] = 1 / nrs[i];
        for (int v = 0; v < nv; v++) {          // normalise; column sums (in a register over the group)
            GK_VEC cs = GK_VLOAD(counts + GK_W * v);
            for (int i = 0; i < g; i++) {
                float* r = R + (i0 + i) * ld + GK_W * v;
                const GK_VEC x = GK_VMUL(GK_VLOAD(r), GK_VSET1(invs[i]));
                GK_VSTORE(r, x);
                cs = GK_VADD(cs, x);
            }
            GK_VSTORE(counts + GK_W * v, cs);
        }
        for (int i = 0; i < g; i++) {
            kms += kss[i] * invs[i] * cinv;
            ens += ess[i] * invs[i] - __builtin_logf(nrs[i]);
        }
    }
    GK_FLUSH_OFF
    acc[0] += kms;
    acc[1] += ens;
}
#undef GK_SG
#undef GK_FULL
#undef GK_ONE
#undef GK_CASES
#undef GK_CASES_WIDE
