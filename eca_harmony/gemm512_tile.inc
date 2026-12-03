// One register tile of each kernel, for GK_CB vectors by GK_RB rows. Included
// repeatedly by gemm512.h with GK_CB, GK_RB, GK_FORV and GK_ROWS set: every
// accumulator is a named variable so that it stays in a register (older
// compilers keep arrays of vectors on the stack).

// out[n, K] = Z[n, d] . Yt[d, Kp]; returns the number of rows done
GK_T static inline long GK_FN(gk_dot)(const float* Z, long n, int d, const float* y0,
                                      int Kp, float* out, long ldo, __mmask16 tail) {
    long i = 0;
    for (; i + GK_RB <= n; i += GK_RB) {
        GK_ROWS(GK_ROWZERO)
        const float* z = Z + i * d;
        const float* y = y0;
        for (int j = 0; j < d; j++, y += Kp) {
            GK_FORV(GK_LOAD, y)
            GK_ROWS(GK_DOT_ROW)
        }
        GK_ROWS(GK_DOT_STORE)
    }
    return i;
}

// At[d, Kp] += X[n, d]^T . R[n, K]; does the first nd PCs' rows of At in
// whole tiles and returns how many it did
GK_T static inline int GK_FN(gk_sum)(const float* X, const float* r0, long ldr, long n,
                                     int d, int nd, float* At, int Kp, __mmask16 tail) {
    int j = 0;
    for (; j + GK_RB <= nd; j += GK_RB) {
        GK_ROWS(GK_ROWZERO)
        const float* x = X + j;
        const float* rr = r0;
        for (long i = 0; i < n; i++, x += d, rr += ldr) {
            GK_FORV(GK_LOADM, rr)
            GK_ROWS(GK_SUM_ROW)
        }
        GK_ROWS(GK_SUM_STORE)
    }
    return j;
}

// Z[n, d] -= R[n, K] . W[K, d]; returns the number of rows done
GK_T static inline long GK_FN(gk_apply)(float* Z, const float* R, long ldr, long n, int d, int K,
                                        const float* w0, long ldw, __mmask16 tail) {
    long i = 0;
    for (; i + GK_RB <= n; i += GK_RB) {
        GK_ROWS(GK_ROWZERO)
        const float* rr = R + i * ldr;
        const float* w = w0;
        for (int k = 0; k < K; k++, w += ldw) {
            GK_FORV(GK_LOADM, w)
            GK_ROWS(GK_APPLY_ROW)
        }
        GK_ROWS(GK_APPLY_STORE)
    }
    return i;
}
#undef GK_CB
#undef GK_RB
#undef GK_FORV
#undef GK_ROWS
