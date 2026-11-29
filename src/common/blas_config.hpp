#pragma once

// Unified BLAS/LAPACK header inclusion
// Handles: Apple Accelerate, Intel MKL, OpenBLAS
//
// This header is included by all source files that use BLAS/LAPACK functions.
// It selects the appropriate backend based on compile-time defines:
//   - __APPLE__:   Use Accelerate.framework
//   - KF_USE_MKL:  Use Intel MKL (Linux/Windows)
//   - Otherwise:   Use generic BLAS (OpenBLAS, etc.)
//
// ILP64 support (64-bit integers):
//   - Accelerate:  Define ACCELERATE_BLAS_ILP64 and ACCELERATE_LAPACK_ILP64
//   - MKL:         Define MKL_ILP64
//   - OpenBLAS:    Define OPENBLAS_USE64BITINT

#if defined(__APPLE__)
    // Apple Accelerate framework (macOS)
    // ILP64 defines must be set BEFORE including Accelerate.h
    #ifdef KF_BLAS_ILP64
        #define ACCELERATE_BLAS_ILP64
        #define ACCELERATE_LAPACK_ILP64
    #endif
    #include <Accelerate/Accelerate.h>

#elif defined(KF_USE_MKL)
    // Intel MKL (Linux/Windows)
    // ILP64 define must be set BEFORE including mkl.h
    #if defined(KF_BLAS_ILP64) && !defined(MKL_ILP64)
        #define MKL_ILP64
    #endif
    #include <mkl.h>

#else
    // Generic BLAS (OpenBLAS, ATLAS, reference BLAS / conda-forge netlib, etc.)
    // For OpenBLAS ILP64, OPENBLAS_USE64BITINT must be defined before cblas.h
    #if defined(KF_BLAS_ILP64) && !defined(OPENBLAS_USE64BITINT)
        #define OPENBLAS_USE64BITINT
    #endif
    #include <cblas.h>

    #if defined(KF_HAVE_OPENBLAS_THREADS)
// Forward-declare OpenBLAS threading helpers.  These are declared in
// OpenBLAS's own cblas.h, but CMake's BLAS::BLAS imported target does
// not propagate include directories, so the wrong (or missing) cblas.h
// may be found.  Declaring them here is harmless if cblas.h already
// provided them.
extern "C" {
int openblas_get_num_threads(void);
void openblas_set_num_threads(int num_threads);
}
    #endif

// OpenBLAS does not export LAPACKE_dsfrk; declare the Fortran symbol directly.
// (MKL and Accelerate already declare dsfrk_ in their own headers.)
// blas_int.h has not been included yet, so use the concrete type directly:
//   LP64 -> int,  ILP64 -> long (int64_t on Linux x86_64)
extern "C" {
    #ifdef KF_BLAS_ILP64
void dsfrk_(
    const char *transr, const char *uplo, const char *trans, const long *n, const long *k,
    const double *alpha, const double *a, const long *lda, const double *beta, double *c
);
    #else
void dsfrk_(
    const char *transr, const char *uplo, const char *trans, const int *n, const int *k,
    const double *alpha, const double *a, const int *lda, const double *beta, double *c
);
    #endif
}

#endif

// Include our integer type definition (must precede the kf_dsfrk wrapper below)
#include "common/blas_int.hpp"

// kf_blas_get_num_threads / kf_blas_set_num_threads:
// Save and restore the BLAS internal thread count around #pragma omp parallel
// regions to prevent oversubscription.
//
// On macOS (Accelerate): No threading control needed - Accelerate uses GCD.
// On Linux with MKL: We DO need to control MKL threading when inside OMP parallel regions.
// On Linux with OpenBLAS (KF_HAVE_OPENBLAS_THREADS): control OpenBLAS threading.
// On generic/netlib BLAS: no-op (symbol is absent).
inline int kf_blas_get_num_threads() {
#if defined(__APPLE__)
    // Accelerate uses GCD; no manual threading control
    return 1;
#elif defined(KF_USE_MKL)
    return mkl_get_max_threads();
#elif defined(KF_HAVE_OPENBLAS_THREADS)
    return openblas_get_num_threads();
#else
    return 1;
#endif
}

inline void kf_blas_set_num_threads(int n) {
#if defined(__APPLE__)
    (void)n;  // no-op: Accelerate handled automatically
#elif defined(KF_USE_MKL)
    mkl_set_num_threads(n);
#elif defined(KF_HAVE_OPENBLAS_THREADS)
    openblas_set_num_threads(n);
#else
    (void)n;
#endif
}

// kf_dsfrk: portable wrapper for LAPACK's DSFRK (RFP symmetric rank-k update).
// Replaces LAPACKE_dsfrk which is not exported by all OpenBLAS builds.
inline void kf_dsfrk(
    char transr, char uplo, char trans, blas_int n, blas_int k, double alpha, const double *a,
    blas_int lda, double beta, double *c
) {
#if defined(KF_USE_MKL) && defined(KF_BLAS_ILP64)
    // MKL ILP64: MKL_INT is 'long long' but blas_int is int64_t = 'long' on Linux.
    // Both are 64-bit; cast to match MKL's declaration and suppress the type mismatch.
    const long long n_ll = n, k_ll = k, lda_ll = lda;
    dsfrk_(&transr, &uplo, &trans, &n_ll, &k_ll, &alpha, a, &lda_ll, &beta, c);
#elif defined(__APPLE__)
    // Accelerate's clapack.h takes non-const pointers.
    double alpha_mut = alpha, beta_mut = beta;
    dsfrk_(&transr, &uplo, &trans, &n, &k, &alpha_mut, const_cast<double *>(a), &lda, &beta_mut, c);
#else
    dsfrk_(&transr, &uplo, &trans, &n, &k, &alpha, a, &lda, &beta, c);
#endif
}

namespace kf {

// Scoped change of the BLAS library's internal thread count, used to keep BLAS
// single-threaded inside OpenMP parallel regions (prevents oversubscription).
// restore() puts the saved value back early; the destructor restores it on every
// exit path, including exceptions.
class BlasThreadGuard {
public:
    BlasThreadGuard() = default;  // disengaged; call engage(n) later
    explicit BlasThreadGuard(int n) { engage(n); }
    ~BlasThreadGuard() { restore(); }
    BlasThreadGuard(const BlasThreadGuard &) = delete;
    BlasThreadGuard &operator=(const BlasThreadGuard &) = delete;

    // Save the current thread count and switch to n threads.
    void engage(int n) {
        restore();
        saved_ = kf_blas_get_num_threads();
        kf_blas_set_num_threads(n);
        active_ = true;
    }
    void restore() {
        if (active_) {
            kf_blas_set_num_threads(saved_);
            active_ = false;
        }
    }

private:
    int saved_ = 1;
    bool active_ = false;
};

}  // namespace kf
