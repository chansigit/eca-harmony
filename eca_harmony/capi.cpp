// The C entry (eca_harmony.h): what `eharmonize` (api.py) does around the kernels of core.cpp, in the same order with
// the same numbers, so that both give the same bits. tests/test_capi.py compares them.
//
// Built without -ffast-math and without -march (build_capi.sh), unlike core.cpp: the checks here must see NaN, the
// sizes must come out as Python computes them, and eca_harmony_init must be able to run on a CPU that is too old.
#include "eca_harmony.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

#include "core.h"

#ifndef ECA_HARMONY_VERSION
#error "ECA_HARMONY_VERSION is not defined: build with build_capi.sh"
#endif
#define API extern "C" __attribute__((visibility("default")))

// (api.py: _FIRST_PASS_CELLS_PER_CLUSTER, HALF_LIMIT, and the default kmeans_sample)
static const double FIRST_PASS_CELLS_PER_CLUSTER = 300, HALF_LIMIT = 16384.0;
static const long long KMEANS_SAMPLE_PER_CLUSTER = 500;

API int eca_harmony_abi(void) { return 1; }

API const char* eca_harmony_version(void) { return ECA_HARMONY_VERSION; }

API const char* eca_harmony_init(void) {
#if defined(__x86_64__) && defined(__linux__)
    // What code built for x86-64-v3 (build_capi.sh's default) may use. AVX2 and FMA from the compiler's runtime, which
    // also asks whether the operating system saves the registers; the rest from CPUID itself (gcc 10's
    // __builtin_cpu_supports does not know "f16c").
    unsigned a, b, c, d;
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        __cpuid(1, a, b, c, d);
        const bool f16c_movbe = (c & bit_F16C) && (c & bit_MOVBE);
        __cpuid_count(7, 0, a, b, c, d);
        const bool bmi = (b & bit_BMI) && (b & bit_BMI2);
        if (f16c_movbe && bmi && __get_cpuid(0x80000001, &a, &b, &c, &d) && (c & bit_ABM))   // (ABM: LZCNT)
            return NULL;
    }
#endif
    return "eca-harmony's C entry needs Linux on an x86-64 CPU with AVX2, FMA, F16C, BMI, BMI2, LZCNT and MOVBE "
           "(x86-64-v3)";
}

API void eca_harmony_defaults(eca_harmony_params* p) {
    memset(p, 0, sizeof(*p));
    p->num_clusters = 0;
    p->max_iterations = 10;
    p->max_clustering_iterations = 2;
    p->num_kmeans_iterations = 25;
    p->kmeans_sample = -1;
    p->seed = 0;
    p->block_proportion = 0.1;
    p->tolerance = 0.01;
    p->theta = 2;
    p->tau = 0;
    p->alpha = 0.2;
    p->sigma = 0.1;
    p->kmeans_tolerance = 1e-2;
    p->kmeans_epochs = 2;
    p->precision = 2;
}

static int fail(char* err, int errlen, const char* format, ...) {
    if (err && errlen > 0) {
        va_list args;
        va_start(args, format);
        vsnprintf(err, (size_t) errlen, format, args);
        va_end(args);
    }
    return 1;
}

// _checks.py, check_float: a finite number in the range, also once rounded to float32 (what the kernels take)
static bool in_range(double value, double lower, bool lower_open, double upper, bool upper_open) {
    if (!isfinite(value)) return false;
    const double v = (double) (float) value;
    if (!isfinite(v)) return false;
    if (lower_open ? v <= lower : v < lower) return false;
    if (lower_open && lower == 0 && v < FLT_MIN) return false;
    return upper_open ? v < upper : v <= upper;
}

// one malloc'd array, freed with the scope
struct Buffer {
    void* p = NULL;
    ~Buffer() { free(p); }
    template <class T> T* take(size_t n) {
        free(p);
        p = malloc((n ? n : 1) * sizeof(T));
        return (T*) p;
    }
    void release() { free(p); p = NULL; }
};

API int eca_harmony_run(const float* X, int64_t n, int d, const int32_t* batch, int num_batches,
                        const eca_harmony_params* p, int threads, float* out, int32_t* info, char* err, int errlen) {
#define FAIL(...) return fail(err, errlen, __VA_ARGS__)
    if (err && errlen > 0) err[0] = 0;
    const char* why = eca_harmony_init();
    if (why) FAIL("%s", why);
    if (!X || !batch || !p || !out || !info) FAIL("X, batch, p, out and info must not be NULL");
    // ---- the checks of eharmonize
    if (n >= 2147483647) FAIL("too many cells");
    if (n < 2) FAIL("needs at least 2 cells, got %lld", (long long) n);
    if (d < 1) FAIL("X must have at least one column");
    if (num_batches < 1) FAIL("num_batches is %d, but must be at least 1", num_batches);
    if (threads < 1) FAIL("threads is %d, but must be at least 1", threads);
    {   // (compared as integers: the two need not be parts of one array)
        const uintptr_t x = (uintptr_t) X, o = (uintptr_t) out, bytes = (uintptr_t) n * (uintptr_t) d * sizeof(float);
        if (x < o + bytes && o < x + bytes) FAIL("out must not overlap X");
    }
    const int N = (int) n, B = num_batches;
    const int K = p->num_clusters ? p->num_clusters : (int) fmax(fmin(100, nearbyint(N / 30.0)), 1);
    if (K < 1) FAIL("num_clusters is %d, but must be at least 1 (or 0: by the number of cells)", K);
    if (K >= N) FAIL("num_clusters is %d, but must be less than the number of cells (%d)", K, N);
    if (p->max_iterations < 1) FAIL("max_iterations is %d, but must be at least 1", p->max_iterations);
    if (p->max_clustering_iterations < 2)
        FAIL("max_clustering_iterations is %d, but must be at least 2", p->max_clustering_iterations);
    if (p->num_kmeans_iterations < 1)
        FAIL("num_kmeans_iterations is %d, but must be at least 1", p->num_kmeans_iterations);
    if (p->kmeans_sample < -1)
        FAIL("kmeans_sample is %lld, but must be at least 0 (or -1: 500 cells per cluster)",
             (long long) p->kmeans_sample);
    if (p->precision < 0 || p->precision > 2) FAIL("precision is %d, but must be 0 (float32), 1 (half) or 2 (auto)",
                                                   p->precision);
#define CHECK(name, lower, lower_open, upper, upper_open, allow_inf, range) \
    if (!(allow_inf && p->name == INFINITY) && !in_range(p->name, lower, lower_open, upper, upper_open)) \
        FAIL(#name " is %g, but must be a finite number in " range, p->name)
    CHECK(block_proportion, 0, true, 1, false, false, "(0, 1]");
    CHECK(tolerance, 0, true, INFINITY, false, true, "(0, inf), or infinite");
    CHECK(kmeans_tolerance, 0, true, INFINITY, false, true, "(0, inf), or infinite");
    CHECK(kmeans_epochs, 0, false, 1000, false, false, "[0, 1000]");
    CHECK(theta, 0, false, INFINITY, false, false, "[0, inf)");
    CHECK(tau, 0, false, INFINITY, false, false, "[0, inf)");
    CHECK(alpha, 0, true, 1, true, false, "(0, 1)");
    CHECK(sigma, 0, true, INFINITY, false, false, "(0, inf)");
#undef CHECK
    if (p->precision == 1 && !eh_have_f16c()) FAIL("precision 1 (half) needs a build with F16C");
    int kl = eh_kernel_level();
    const char* kernels = getenv("ECA_HARMONY_KERNELS");
    if (kernels && !strcmp(kernels, "avx2")) kl = kl < 1 ? kl : 1;
    else if (kernels && *kernels && strcmp(kernels, "auto"))
        FAIL("ECA_HARMONY_KERNELS must be 'auto' or 'avx2' for the C entry, not '%s'", kernels);
    if (kl < 1) FAIL("this build has no kernels for this CPU");
    // the codes: in range, and every one used (a batch without cells would turn the correction into NaN)
    {
        Buffer used_buffer;
        char* used = used_buffer.take<char>((size_t) B);
        if (!used) FAIL("out of memory");
        memset(used, 0, (size_t) B);
        for (int i = 0; i < N; i++) {
            if (batch[i] < 0 || batch[i] >= B)
                FAIL("batch[%d] is %d, but must be in [0, %d)", i, (int) batch[i], B);
            used[batch[i]] = 1;
        }
        for (int b = 0; b < B; b++)
            if (!used[b]) FAIL("no cell has batch code %d: the codes must be 0..%d, all of them used", b, B - 1);
    }

    const int T = threads < N ? threads : N;
    const int by_proportion = (int) ceil(N * p->block_proportion);
    const int block_size = by_proportion > N ? N : by_proportion < 1 ? 1 : by_proportion;
    // (the kernels count cells past a block's start in an int)
    if ((long long) N + block_size > 2147483647)
        FAIL("too many cells for block_proportion %g: cells plus cells per block must be below 2^31", p->block_proportion);
    const long long kmeans_sample = p->kmeans_sample < 0 ? KMEANS_SAMPLE_PER_CLUSTER * K : p->kmeans_sample;
    bool half = p->precision != 0 && eh_have_f16c();
    const size_t cells = (size_t) N * (size_t) d;

    // ---- the working arrays, in block order: a copy of the PCs and the normalised PCs, both float16 with `half`
    Buffer order_buffer, lab_buffer, P_buffer, Z_buffer, Ph_buffer, Zh_buffer, sample_buffer, Y_buffer;
    int* order = order_buffer.take<int>(N);
    int* lab = lab_buffer.take<int>(N);
    float* P = NULL;
    float* Z = NULL;
    uint16_t* Ph = NULL;
    uint16_t* Zh = NULL;
    if (!order || !lab) FAIL("out of memory");
    while (true) {
        if (half) {
            Ph = Ph_buffer.take<uint16_t>(cells);
            Zh = Zh_buffer.take<uint16_t>(cells);
        } else {
            P = P_buffer.take<float>(cells);
            Z = Z_buffer.take<float>(cells);
        }
        if (half ? !Ph || !Zh : !P || !Z) FAIL("out of memory");
        const int bad = eh_prepare((const char*) X, (ptrdiff_t) d * (ptrdiff_t) sizeof(float), 0, N, d, batch, B,
                                   block_size, p->seed, order, lab, P, Ph, Z, Zh, half, (float) HALF_LIMIT, T);
        if (bad < 0) FAIL("out of memory");
        if (bad & 1) FAIL("X contains NaN/infinite values or an all-zero row");
        if (!(bad & 2)) break;
        // a value too large for half precision: float32 instead
        if (p->precision == 1)
            FAIL("X has values of magnitude %g or more, too large for precision 1 (half); use 0 (float32) or 2 (auto)",
                 HALF_LIMIT);
        half = false;
        Ph_buffer.release();
        Zh_buffer.release();
        Ph = Zh = NULL;
    }
    // the first, penalty-free assignment pass only has to estimate the cluster sizes and centroids: on as many
    // blocks as hold this many cells per cluster
    const int first_blocks = (int) ceil(FIRST_PASS_CELLS_PER_CLUSTER * K / block_size);

    // ---- k-means on every `step`-th cell of the block order: a random sample with every batch in proportion
    const float* sample = Z;
    int M = N;
    if (kmeans_sample == 0 || kmeans_sample >= N) {
        if (half) {   // (a float32 copy of all of Z)
            float* all = sample_buffer.take<float>(cells);
            if (!all) FAIL("out of memory");
            eh_half_to_float(all, Zh, cells);
            sample = all;
        }
    } else {
        const long long most = kmeans_sample > K + 1 ? kmeans_sample : K + 1;
        const long long step = N / most > 1 ? N / most : 1;
        M = (int) ((N + step - 1) / step);
        float* rows = sample_buffer.take<float>((size_t) M * d);
        if (!rows) FAIL("out of memory");
        for (int i = 0; i < M; i++) {
            const size_t from = (size_t) i * (size_t) step * d;
            if (half) eh_half_to_float(rows + (size_t) i * d, Zh + from, d);
            else memcpy(rows + (size_t) i * d, Z + from, (size_t) d * sizeof(float));
        }
        sample = rows;
    }
    float* Y = Y_buffer.take<float>((size_t) K * d);
    if (!Y) FAIL("out of memory");
    void* pinned = eh_pin(T);
    int kmeans_iterations, status, iterations = 0, converged = 0;
    double seconds[5] = {0, 0, 0, 0, 0};
    if (p->kmeans_epochs > 0) {
        // e-means: moving-average centroids updated batch by batch
        status = eh_emeans(kl, sample, M, d, Y, K, p->kmeans_epochs, EH_EMEANS_BATCH, p->seed, T < M ? T : M);
        kmeans_iterations = (int) ceil(p->kmeans_epochs);   // passes begun (as on the GPU)
    } else {
        status = kmeans_iterations = eh_kmeans(kl, sample, M, d, Y, K, p->num_kmeans_iterations,
                                               (float) (p->kmeans_tolerance > 3e38 ? 3e38 : p->kmeans_tolerance),
                                               p->seed, T < M ? T : M);
    }
    sample_buffer.release();
    if (status >= 0)
        // (an infinite tolerance as a finite one: core.cpp is built with -ffast-math, which assumes no infinities)
        status = eh_run(kl, (const char*) X, (ptrdiff_t) d * (ptrdiff_t) sizeof(float), 0, P, Ph, Z, Zh, half, order,
                        lab, Y, out, N, d, K, B, block_size, p->max_iterations, p->max_clustering_iterations,
                        (float) (p->tolerance > 3e38 ? 3e38 : p->tolerance), (float) p->theta, (float) p->tau,
                        (float) p->alpha, (float) p->sigma, first_blocks, T, NULL, seconds, &iterations, &converged);
    eh_unpin(T, pinned);
    if (status < 0) FAIL("out of memory");
    if (status) FAIL("the objective became NaN or infinite, so the result is not valid");
    info[0] = iterations;
    info[1] = converged;
    info[2] = kmeans_iterations;
    info[3] = half;
    return 0;
#undef FAIL
}
