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
#undef GK_FULL
#undef GK_ONE
#undef GK_CASES
#undef GK_CASES_WIDE
