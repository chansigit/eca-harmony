// The kernels of the CPU implementation (core.cpp), shared by the Python module (fast.pyx, which only converts its
// arguments and calls them) and the C entry (capi.cpp, eca_harmony.h): one copy of the algorithm, the same results.
// Internal to those two; not installed as an interface of its own.
#ifndef ECA_HARMONY_CORE_H
#define ECA_HARMONY_CORE_H
#include <stddef.h>
#include <stdint.h>

// The BLAS's sgemm (Fortran interface), for kernel level 0. The Python module sets it when it is imported (SciPy's); a
// library without one must not ask for level 0.
typedef void (*eh_sgemm_t)(char* transa, char* transb, int* m, int* n, int* k, float* alpha, float* a, int* lda,
                           float* b, int* ldb, float* beta, float* c, int* ldc);
void eh_set_sgemm(eh_sgemm_t sgemm);

// 2: the CPU runs the AVX-512 kernels of gemm_kernels.h; 1: the AVX2 + FMA ones; 0: neither (the BLAS and a compiled loop).
int eh_kernel_level(void);
// Whether this build can store the working arrays as float16 (compiled with F16C).
int eh_have_f16c(void);
void eh_half_to_float(float* dst, const uint16_t* src, size_t n);

// A team of `threads` threads pinned one per CPU when that is all of the calling thread's CPUs; the handle gives the
// CPU set back (NULL: nothing was pinned). See core.cpp.
void* eh_pin(int threads);
void eh_unpin(int threads, void* saved);

// The four steps, on plain arrays. PCs: `base` points at the first element of the caller's N x d matrix, rows `step`
// bytes apart and contiguous, of double if `dbl`, else float. With `h16` the working arrays are Ph / Zh (float16 bits)
// and P / Z are not touched; without it the other way round. `kl`: the kernel level to use. Every one returns -1 when
// it runs out of memory.

// The block order (order, lab: N ints each) and, in that order, the copy of the PCs and the row-normalised PCs.
// Returns 0, or 1 if a row is all zero or not finite, plus 2 (with h16) if a magnitude is half_limit or more.
int eh_prepare(const char* base, ptrdiff_t step, int dbl, int N, int d, const int* batch, int B, int bs,
               unsigned long long seed, int* order, int* lab, float* P, uint16_t* Ph, float* Z, uint16_t* Zh, int h16,
               float half_limit, int num_threads);

// Lloyd's k-means on the M unit rows of X: Y (K x d) gets the centroids. Returns the iterations done.
int eh_kmeans(int kl, const float* X, int M, int d, float* Y, int K, int max_iter, float tol, unsigned long long seed,
              int num_threads);

// e-means on the M unit rows of X: Y (K x d) gets the centroids. batch_factor: times the paper's batch law
// (EH_EMEANS_BATCH is what `eharmonize` uses; fast.pyx, EMEANS_BATCH, says why). Returns the batch size.
#define EH_EMEANS_BATCH 4.0
int eh_emeans(int kl, const float* X, int M, int d, float* Y, int K, double num_epochs, double batch_factor,
              unsigned long long seed, int num_threads);

// Harmony on the arrays from eh_prepare, Y holding the initial centroids: the corrected PCs go to out (N x d, original
// order). report (optional) is called with the objective of every iteration, and stops the run by returning nonzero;
// tm: 5 timings, added to. Returns 0, 1 if the objective became NaN or infinite, or 2 if report stopped the run (out is
// then not valid).
int eh_run(int kl, const char* base, ptrdiff_t step, int dbl, const float* P, const uint16_t* Ph, float* Z,
           uint16_t* Zh, int h16, const int* order, const int* lab, float* Y, float* out, int N, int d, int K, int B,
           int bs, int max_iter, int n_clust, float tol, float theta, float tau, float alpha, float sigma,
           int first_blocks, int num_threads, int (*report)(int iteration, double objective), double* tm,
           int* iterations, int* converged);

#endif
