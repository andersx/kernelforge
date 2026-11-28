#pragma once
/*
 * Precision traits: map a scalar type to the matching cuBLAS / cuSOLVER routine,
 * so the RFP factorization and solve are written once (curfp_pftrf.cpp,
 * curfp_pftrs.cpp) and instantiated for float and double.
 */

#include <cusolverDn.h>

#include <cublas_v2.h>

template <typename T>
struct CurfpBlas;

template <>
struct CurfpBlas<float> {
    static constexpr auto potrf_bufferSize = cusolverDnSpotrf_bufferSize;
    static constexpr auto potrf = cusolverDnSpotrf;
    static constexpr auto trsm = cublasStrsm;
    static constexpr auto syrk = cublasSsyrk;
    static constexpr auto gemm = cublasSgemm;
};

template <>
struct CurfpBlas<double> {
    static constexpr auto potrf_bufferSize = cusolverDnDpotrf_bufferSize;
    static constexpr auto potrf = cusolverDnDpotrf;
    static constexpr auto trsm = cublasDtrsm;
    static constexpr auto syrk = cublasDsyrk;
    static constexpr auto gemm = cublasDgemm;
};
