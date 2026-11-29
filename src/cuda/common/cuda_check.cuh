#pragma once
// Error-checking macros for CUDA runtime, cuBLAS, cuSOLVER and cuRFP calls.
//
// All macros THROW (c10::Error -> Python RuntimeError) instead of printing and
// calling abort(): a failing GPU call must never kill the user's Python process.
//
//   KF_CUDA_CHECK(cudaMemcpyAsync(...));
//   my_kernel<<<grid, block, 0, stream>>>(...);
//   KF_CUDA_LAUNCH_CHECK();

#include "cuda/curfp/curfp.h"

#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <c10/cuda/CUDAException.h>
#include <c10/util/Exception.h>
#include <cublas_v2.h>

#define KF_CUDA_CHECK(call)                 \
    do {                                    \
        const cudaError_t kf_err_ = (call); \
        TORCH_CHECK(                        \
            kf_err_ == cudaSuccess,         \
            "CUDA error: ",                 \
            cudaGetErrorString(kf_err_),    \
            " (",                           \
            #call,                          \
            ")"                             \
        );                                  \
    } while (0)

// Check for errors from the most recent kernel launch.
#define KF_CUDA_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()

#define KF_CUBLAS_CHECK(call)                 \
    do {                                      \
        const cublasStatus_t kf_st_ = (call); \
        TORCH_CHECK(                          \
            kf_st_ == CUBLAS_STATUS_SUCCESS,  \
            "cuBLAS error ",                  \
            static_cast<int>(kf_st_),         \
            " (",                             \
            #call,                            \
            ")"                               \
        );                                    \
    } while (0)

#define KF_CUSOLVER_CHECK(call)                 \
    do {                                        \
        const cusolverStatus_t kf_st_ = (call); \
        TORCH_CHECK(                            \
            kf_st_ == CUSOLVER_STATUS_SUCCESS,  \
            "cuSOLVER error ",                  \
            static_cast<int>(kf_st_),           \
            " (",                               \
            #call,                              \
            ")"                                 \
        );                                      \
    } while (0)

#define KF_CURFP_CHECK(call)                 \
    do {                                     \
        const curfpStatus_t kf_st_ = (call); \
        TORCH_CHECK(                         \
            kf_st_ == CURFP_STATUS_SUCCESS,  \
            "cuRFP error ",                  \
            static_cast<int>(kf_st_),        \
            " (",                            \
            #call,                           \
            ")"                              \
        );                                   \
    } while (0)
