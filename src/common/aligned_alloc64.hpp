#pragma once
// 64-byte aligned double buffers for SIMD/cache-friendly kernels.
//
//   kf::AlignedBuffer buf(n);        // RAII: freed on scope exit (incl. exceptions)
//   double *p = buf.data();
//
//   double *raw = aligned_alloc_64(n);  // manual ownership, e.g. handed to a NumPy capsule
//   aligned_free_64(raw);

#include "common/constants.hpp"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>

#if defined(_WIN32)
    #include <malloc.h>
#endif

inline double *aligned_alloc_64(std::size_t nelems) {
    const std::size_t bytes = (nelems == 0 ? 1 : nelems) * sizeof(double);
#if defined(_WIN32)
    void *p = _aligned_malloc(bytes, kf::ALIGNMENT_BYTES);
    if (p == nullptr) throw std::bad_alloc();
#else
    void *p = nullptr;
    if (posix_memalign(&p, kf::ALIGNMENT_BYTES, bytes) != 0) throw std::bad_alloc();
#endif
    return static_cast<double *>(p);
}

inline void aligned_free_64(void *p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

namespace kf {

struct AlignedFree {
    void operator()(double *p) const { aligned_free_64(p); }
};

// Owning, 64-byte aligned, uninitialised double array.
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(std::size_t nelems) : p_(aligned_alloc_64(nelems)), n_(nelems) {}
    double *data() const { return p_.get(); }
    std::size_t size() const { return n_; }
    // Transfer ownership to the caller (e.g. a NumPy capsule); free with aligned_free_64.
    double *release() { return p_.release(); }

private:
    std::unique_ptr<double[], AlignedFree> p_;
    std::size_t n_ = 0;
};

}  // namespace kf
