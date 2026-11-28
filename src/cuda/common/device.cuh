#pragma once
// Device helpers that make KernelForge CUDA code a good PyTorch citizen:
//
//  * all work is issued on PyTorch's *current* stream (honours torch.cuda.stream(),
//    CUDA-graph capture, and orders correctly with surrounding torch ops);
//  * cuBLAS / cuSOLVER handles come from PyTorch's per-device, per-stream pool;
//  * scratch memory comes from PyTorch's caching allocator (visible to
//    torch.cuda.memory_allocated(), no device-wide sync on free, no OOM fights).

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstddef>
#include <cstdlib>

#include "cuda/common/cuda_check.cuh"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>

namespace kf::cuda {

// PyTorch's current CUDA stream on the current device.
inline cudaStream_t current_stream() {
    return at::cuda::getCurrentCUDAStream().stream();
}

// PyTorch's cuBLAS handle, bound to the current stream. KernelForge float32 GEMMs
// must not depend on torch.backends.cuda.matmul.allow_tf32, so TF32 is disabled
// explicitly (PyTorch re-applies its own math mode every time it hands out the handle).
inline cublasHandle_t blas_handle() {
    cublasHandle_t h = at::cuda::getCurrentCUDABlasHandle();
    KF_CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
    return h;
}

// cuSOLVER dense handle for the current device, bound to the current stream.
// (PyTorch's own cuSOLVER handle pool lives in the lazily-loaded linalg library and is
// not exported to extensions.) One handle per thread and device; intentionally never
// destroyed, since destruction at thread exit can run after CUDA teardown.
inline cusolverDnHandle_t solver_handle() {
    constexpr int kMaxDevices = 64;
    thread_local cusolverDnHandle_t handles[kMaxDevices] = {};
    int dev = 0;
    KF_CUDA_CHECK(cudaGetDevice(&dev));
    TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "unsupported CUDA device index ", dev);
    if (handles[dev] == nullptr) KF_CUSOLVER_CHECK(cusolverDnCreate(&handles[dev]));
    KF_CUSOLVER_CHECK(cusolverDnSetStream(handles[dev], current_stream()));
    return handles[dev];
}

// Scoped device allocation from PyTorch's caching allocator. Freed (stream-ordered)
// when it goes out of scope, so error paths that throw do not leak.
class DeviceAlloc {
public:
    DeviceAlloc() = default;
    explicit DeviceAlloc(size_t bytes)
        : ptr_(c10::cuda::CUDACachingAllocator::get()->allocate(bytes)) {}
    void *get() const { return ptr_.get(); }
    template <class T>
    T *as() const {
        return static_cast<T *>(ptr_.get());
    }

private:
    c10::DataPtr ptr_;
};

// Raw caching-allocator allocation for buffers whose lifetime is managed by hand.
inline void *device_malloc(size_t bytes) {
    return c10::cuda::CUDACachingAllocator::raw_alloc(bytes);
}
inline void device_free(void *p) {
    if (p != nullptr) c10::cuda::CUDACachingAllocator::raw_delete(p);
}

inline void stream_sync() {
    KF_CUDA_CHECK(cudaStreamSynchronize(current_stream()));
}

// Drop-in for cudaMemcpy: copy on the current stream; host-involving copies
// complete before returning (same host-visible semantics as cudaMemcpy).
inline void memcpy_sync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind) {
    const cudaStream_t s = current_stream();
    KF_CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, s));
    if (kind != cudaMemcpyDeviceToDevice) KF_CUDA_CHECK(cudaStreamSynchronize(s));
}

inline void memset_async(void *p, int value, size_t bytes) {
    KF_CUDA_CHECK(cudaMemsetAsync(p, value, bytes, current_stream()));
}

// Developer timing output (CUDA events + stderr) is opt-in: set KF_PROFILE=1.
// When disabled no events are created/recorded and no host synchronisation happens.
inline bool profiling_enabled() {
    static const bool on = [] {
        const char *e = std::getenv("KF_PROFILE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

}  // namespace kf::cuda

#define KF_PROF(call)                                             \
    do {                                                          \
        if (::kf::cuda::profiling_enabled()) KF_CUDA_CHECK(call); \
    } while (0)
