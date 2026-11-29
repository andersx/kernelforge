#pragma once
// Index maps for LAPACK Rectangular Full Packed (RFP) storage with TRANSR='N'.
// Usable from host and device code. Arithmetic is done in the common type of the
// arguments (so each call site keeps its integer width); the result is long long.

#include <type_traits>

#if defined(__CUDACC__)
    #define KF_HOST_DEVICE __host__ __device__
#else
    #define KF_HOST_DEVICE
#endif

namespace kf {

// UPLO='U': (i, j) with 0 <= i <= j < n  ->  0-based position in the n(n+1)/2 array.
template <class N, class I, class J>
KF_HOST_DEVICE inline long long rfp_index_upper(N n_, I i_, J j_) {
    using T = std::common_type_t<N, I, J>;
    const T n = static_cast<T>(n_), i = static_cast<T>(i_), j = static_cast<T>(j_);
    const T k = n / 2;
    const T stride = (n % 2 == 0) ? (n + 1) : n;
    if (j >= k) return static_cast<long long>(j - k) * static_cast<long long>(stride) + i;
    return static_cast<long long>(i) * static_cast<long long>(stride) + (j + k + 1);
}

// UPLO='L': (i, j) with 0 <= j <= i < n  ->  0-based position in the n(n+1)/2 array.
template <class N, class I, class J>
KF_HOST_DEVICE inline long long rfp_index_lower(N n_, I i_, J j_) {
    using T = std::common_type_t<N, I, J>;
    const T n = static_cast<T>(n_), i = static_cast<T>(i_), j = static_cast<T>(j_);
    if (n % 2 == 1) {
        const T n1 = (n + 1) / 2;
        if (j < n1) return static_cast<long long>(i) + static_cast<long long>(j) * n;
        return static_cast<long long>(n) + (j - n1) + static_cast<long long>(i - n1) * n;
    }
    const T nk = n / 2;
    if (j < nk) return 1LL + i + static_cast<long long>(j) * (n + 1);
    return static_cast<long long>(j - nk) + static_cast<long long>(i - nk) * (n + 1);
}

}  // namespace kf
