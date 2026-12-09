// The C entry of eca-harmony's CPU implementation: `eharmonize` without Python, in libeca_harmony.so (built by
// build_capi.sh). It runs the same code as the Python function (core.cpp) and, for the same input, codes, parameters
// and CPU, gives the same bits.
#ifndef ECA_HARMONY_H
#define ECA_HARMONY_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// 1. Raised when a signature or the parameter structure changes: check it before calling anything else.
int eca_harmony_abi(void);
// The package version. A build that is not a release carries its commit ("0.2.7+g1a2b3c4"), and ".dirty" after it if
// the sources had uncommitted changes.
const char* eca_harmony_version(void);
// NULL if this build can run on this CPU (x86-64 with AVX2, FMA and F16C), else the reason.
const char* eca_harmony_init(void);

// The parameters of `eharmonize`, documented there (api.py). eca_harmony_defaults sets them to its defaults.
typedef struct eca_harmony_params {
    int32_t num_clusters;                // 0: by the number of cells, clip(round(n / 30), 1, 100)
    int32_t max_iterations;
    int32_t max_clustering_iterations;
    int32_t num_kmeans_iterations;       // of Lloyd's k-means, used when kmeans_epochs is 0
    int64_t kmeans_sample;               // -1: 500 cells per cluster; 0: all cells
    uint64_t seed;                       // (a negative Python seed: modulo 2^64)
    double block_proportion;
    double tolerance;                    // may be infinite
    double theta;
    double tau;
    double alpha;
    double sigma;
    double kmeans_tolerance;             // may be infinite
    double kmeans_epochs;                // passes of e-means; 0: Lloyd's k-means instead
    int32_t precision;                   // of the working arrays: 0 float32, 1 half, 2 auto (half unless a value is
                                         // too large for it)
} eca_harmony_params;
void eca_harmony_defaults(eca_harmony_params* p);

// X: n x d row-major, only read. batch: n codes in [0, num_batches), every code used; the result depends on which
// batch has which code (`eharmonize` numbers the labels in sorted order). out: n x d, the corrected embedding, rows as
// in X; must not overlap X. info: 4 values, the iterations done, whether they converged (1 / 0), the k-means
// iterations, and whether the working arrays were float16 (1 / 0).
// threads: how many threads to use, at least 1. The result does not depend on it. If it is the number of CPUs the
// calling thread may run on, the threads are pinned one per CPU during the call (and released before it returns).
// Returns 0, or nonzero with the reason in err (errlen bytes, NUL-terminated; may be NULL); out is then not valid.
// Calls do not share state and may overlap. The kernels are the AVX-512 ones where the CPU has them, else the AVX2
// ones (their results differ in the last bits); ECA_HARMONY_KERNELS=avx2 in the environment forces the latter.
int eca_harmony_run(const float* X, int64_t n, int d, const int32_t* batch, int num_batches,
                    const eca_harmony_params* p, int threads, float* out, int32_t* info, char* err, int errlen);

#ifdef __cplusplus
}
#endif
#endif
