// C++ standard library
#include <stdexcept>

// Third-party libraries
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// Project headers
#include "common/aligned_alloc64.hpp"
#include "common/blas_int.hpp"
#include "core/kernels/global_kernels.hpp"

namespace py = pybind11;

static void check_2d(const py::array &X) {
    if (X.ndim() != 2) {
        throw std::invalid_argument("X must be 2D (n, rep_size) in row-major (C) order.");
    }
}

py::array_t<double> kernel_symm_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X, double sigma
) {
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be positive.");
    check_2d(X);
    auto bufX = X.request();

    blas_int n = static_cast<blas_int>(bufX.shape[0]);         // rows
    blas_int rep_size = static_cast<blas_int>(bufX.shape[1]);  // cols
    double *Xptr = static_cast<double *>(bufX.ptr);
    const double alpha = -1.0 / (2.0 * sigma * sigma);

    // Allocate aligned K (row-major, n x n)
    std::size_t nelems = static_cast<std::size_t>(n) * static_cast<std::size_t>(n);
    double *Kptr = aligned_alloc_64(nelems);

    // Capsule to free aligned memory when NumPy array is GC'd
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    // Make a NumPy view over Kptr (row-major)
    py::array_t<double> K(
        {n, n},
        {static_cast<py::ssize_t>(n) * static_cast<py::ssize_t>(sizeof(double)),
         static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    // Compute
    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_symm(Xptr, n, rep_size, alpha, Kptr);
    }

    return K;
}

py::array_t<double> kernel_symm_rfp_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X, double sigma
) {
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be positive.");
    check_2d(X);
    auto bufX = X.request();

    blas_int n = static_cast<blas_int>(bufX.shape[0]);         // rows
    blas_int rep_size = static_cast<blas_int>(bufX.shape[1]);  // cols
    double *Xptr = static_cast<double *>(bufX.ptr);
    const double alpha = -1.0 / (2.0 * sigma * sigma);

    // RFP output size: n*(n+1)/2
    const std::size_t nt = static_cast<std::size_t>(n) * (static_cast<std::size_t>(n) + 1) / 2;
    double *arf = aligned_alloc_64(nt);

    // Capsule to free aligned memory when NumPy array is GC'd
    auto capsule = py::capsule(arf, [](void *p) { aligned_free_64(p); });

    // Make a NumPy 1D array over arf (C-contiguous)
    py::array_t<double> K_rfp(
        {static_cast<py::ssize_t>(nt)},
        {static_cast<py::ssize_t>(sizeof(double))},
        arf,
        capsule
    );

    // Compute
    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_symm_rfp(Xptr, n, rep_size, alpha, arf);
    }

    return K_rfp;
}

py::array_t<double> kernel_asymm_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X1,  // (n1,d)
    py::array_t<double, py::array::c_style | py::array::forcecast> X2,  // (n2,d)
    double sigma
) {
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be positive.");
    check_2d(X1);
    check_2d(X2);

    const std::size_t n1 = static_cast<std::size_t>(X1.shape(0));
    const std::size_t d1 = static_cast<std::size_t>(X1.shape(1));
    const std::size_t n2 = static_cast<std::size_t>(X2.shape(0));
    const std::size_t d2 = static_cast<std::size_t>(X2.shape(1));
    if (d1 != d2)
        throw std::invalid_argument("X1.shape[1] must equal X2.shape[1] (feature dimension d).");
    const double alpha = -1.0 / (2.0 * sigma * sigma);

    // Aligned (n1 x n2) output
    const std::size_t nelems = n2 * n1;
    double *Kptr = aligned_alloc_64(nelems);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(n1), static_cast<py::ssize_t>(n2)},
        {static_cast<py::ssize_t>(n2 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    auto X1v = X1.unchecked<2>();
    auto X2v = X2.unchecked<2>();

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian(X1v.data(0, 0), X2v.data(0, 0), n1, n2, d1, alpha, Kptr);
    }

    return K;
}

static py::array_t<double> gaussian_jacobian_batch_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X1,   // (N1, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX1,  // (N1, D, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X2,   // (N2, M)
    double sigma
) {
    if (X1.ndim() != 2) throw std::invalid_argument("X1 must be 2D (N1,M).");
    if (dX1.ndim() != 3) throw std::invalid_argument("dX1 must be 3D (N1,D,M).");
    if (X2.ndim() != 2) throw std::invalid_argument("X2 must be 2D (N2,M).");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0.");

    const auto N1 = static_cast<std::size_t>(X1.shape(0));
    const auto M = static_cast<std::size_t>(X1.shape(1));

    if (static_cast<std::size_t>(dX1.shape(0)) != N1)
        throw std::invalid_argument("dX1.shape[0] must equal X1.shape[0] (N1).");
    const auto D = static_cast<std::size_t>(dX1.shape(1));  // = 3N (query)
    if (static_cast<std::size_t>(dX1.shape(2)) != M)
        throw std::invalid_argument("dX1.shape[2] must equal X1.shape[1] (M).");
    if (D == 0) throw std::invalid_argument("D (last dim of dX1) must be > 0.");

    const auto N2 = static_cast<std::size_t>(X2.shape(0));
    const auto Mx = static_cast<std::size_t>(X2.shape(1));
    if (Mx != M) throw std::invalid_argument("X2.shape[1] must equal M.");

    // Raw pointers (contiguous due to c_style|forcecast)
    auto x1 = X1.unchecked<2>();    // (N1,M)
    auto dx1 = dX1.unchecked<3>();  // (N1,D,M)
    auto x2 = X2.unchecked<2>();    // (N2,M)

    const double *X1p = x1.data(0, 0);
    const double *dX1p = dx1.data(0, 0, 0);
    const double *X2p = x2.data(0, 0);

    // Output (N1*D, N2)
    py::array_t<double> K({static_cast<py::ssize_t>(N1 * D), static_cast<py::ssize_t>(N2)});
    auto Kv = K.mutable_unchecked<2>();
    double *Kp = Kv.mutable_data(0, 0);

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_jacobian(X1p, dX1p, X2p, N1, N2, M, D, sigma, Kp);
    }
    return K;
}

static py::array_t<double> gaussian_jacobian_t_batch_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X1,   // (N1, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X2,   // (N2, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX2,  // (N2, D, M)
    double sigma
) {
    if (X1.ndim() != 2) throw std::invalid_argument("X1 must be 2D (N1,M).");
    if (X2.ndim() != 2) throw std::invalid_argument("X2 must be 2D (N2,M).");
    if (dX2.ndim() != 3) throw std::invalid_argument("dX2 must be 3D (N2,D,M).");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0.");

    const auto N1 = static_cast<std::size_t>(X1.shape(0));
    const auto M1 = static_cast<std::size_t>(X1.shape(1));

    const auto N2 = static_cast<std::size_t>(X2.shape(0));
    const auto M2 = static_cast<std::size_t>(X2.shape(1));

    if (M1 != M2) throw std::invalid_argument("X1.shape[1] must equal X2.shape[1] (M).");

    const auto M = M1;

    if (static_cast<std::size_t>(dX2.shape(0)) != N2)
        throw std::invalid_argument("dX2.shape[0] must equal X2.shape[0] (N2).");
    const auto D = static_cast<std::size_t>(dX2.shape(1));
    if (D == 0) throw std::invalid_argument("D (second dim of dX2) must be > 0.");
    if (static_cast<std::size_t>(dX2.shape(2)) != M)
        throw std::invalid_argument("dX2.shape[2] must equal X2.shape[1] (M).");

    // Raw pointers (contiguous due to c_style|forcecast)
    auto x1 = X1.unchecked<2>();    // (N1,M)
    auto x2 = X2.unchecked<2>();    // (N2,M)
    auto dx2 = dX2.unchecked<3>();  // (N2,D,M)

    const double *X1p = x1.data(0, 0);
    const double *X2p = x2.data(0, 0);
    const double *dX2p = dx2.data(0, 0, 0);

    // Output (N1, N2*D)
    py::array_t<double> K({static_cast<py::ssize_t>(N1), static_cast<py::ssize_t>(N2 * D)});
    auto Kv = K.mutable_unchecked<2>();
    double *Kp = Kv.mutable_data(0, 0);

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_jacobian_t(X1p, X2p, dX2p, N1, N2, M, D, sigma, Kp);
    }
    return K;
}

static py::array_t<double> rbf_hessian_full_tiled_gemm_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X1,   // (N1, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX1,  // (N1, D1, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X2,   // (N2, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX2,  // (N2, D2, M)
    double sigma, py::object tile_B_obj                                  /* int or None */
) {
    if (X1.ndim() != 2) throw std::invalid_argument("X1 must be 2D (N1,M).");
    if (X2.ndim() != 2) throw std::invalid_argument("X2 must be 2D (N2,M).");
    if (dX1.ndim() != 3) throw std::invalid_argument("dX1 must be 3D (N1,D1,M).");
    if (dX2.ndim() != 3) throw std::invalid_argument("dX2 must be 3D (N2,D2,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const std::size_t N1 = static_cast<std::size_t>(X1.shape(0));
    const std::size_t M = static_cast<std::size_t>(X1.shape(1));
    const std::size_t N2 = static_cast<std::size_t>(X2.shape(0));
    const std::size_t Mx = static_cast<std::size_t>(X2.shape(1));

    if (Mx != M) throw std::invalid_argument("X2.shape[1] must equal X1.shape[1] (M).");

    if (static_cast<std::size_t>(dX1.shape(0)) != N1)
        throw std::invalid_argument("dX1.shape[0] must equal X1.shape[0] (N1).");
    const std::size_t D1 = static_cast<std::size_t>(dX1.shape(1));
    if (D1 == 0) throw std::invalid_argument("D1 must be > 0.");
    if (static_cast<std::size_t>(dX1.shape(2)) != M)
        throw std::invalid_argument("dX1.shape[2] must equal X1.shape[1] (M).");

    if (static_cast<std::size_t>(dX2.shape(0)) != N2)
        throw std::invalid_argument("dX2.shape[0] must equal X2.shape[0] (N2).");
    const std::size_t D2 = static_cast<std::size_t>(dX2.shape(1));
    if (D2 == 0) throw std::invalid_argument("D2 must be > 0.");
    if (static_cast<std::size_t>(dX2.shape(2)) != M)
        throw std::invalid_argument("dX2.shape[2] must equal X2.shape[1] (M).");

    // tile_B: default 0 means "choose heuristic" inside the core
    std::size_t tile_B = 0;
    if (!tile_B_obj.is_none()) {
        long tb = tile_B_obj.cast<long>();
        if (tb < 0) throw std::invalid_argument("tile_B must be >= 0 (0 means auto).");
        tile_B = static_cast<std::size_t>(tb);
    }

    // Prepare output ((N1*D1) x (N2*D2))
    // py::array_t<double> H({ static_cast<py::ssize_t>(N1*D1),
    //                         static_cast<py::ssize_t>(N2*D2) });
    // auto Hv = H.mutable_unchecked<2>();

    // Raw pointers (arrays are C-contiguous due to c_style|forcecast)
    const double *X1p = X1.unchecked<2>().data(0, 0);
    const double *dX1p = dX1.unchecked<3>().data(0, 0, 0);
    const double *X2p = X2.unchecked<2>().data(0, 0);
    const double *dX2p = dX2.unchecked<3>().data(0, 0, 0);
    // double* Hout       = Hv.mutable_data(0,0);

    // Number of elements
    const std::size_t nelems = static_cast<std::size_t>(N1) * D1 * N2 * D2;

    // Allocate aligned memory (e.g. 64-byte aligned)
    double *Hptr = aligned_alloc_64(nelems);

    // Capsule to free when Python GC runs
    auto capsule = py::capsule(Hptr, [](void *p) { aligned_free_64(p); });

    // Build NumPy array with shape (N1*D1, N2*D2)
    py::array_t<double> H(
        {static_cast<py::ssize_t>(N1 * D1), static_cast<py::ssize_t>(N2 * D2)},
        {static_cast<py::ssize_t>(N2 * D2 * sizeof(double)),  // row stride
         static_cast<py::ssize_t>(sizeof(double))},           // col stride
        Hptr,
        capsule
    );

    {
        py::gil_scoped_release nogil;
        kf::global::
            kernel_gaussian_hessian(X1p, dX1p, X2p, dX2p, N1, N2, M, D1, D2, sigma, tile_B, Hptr);
    }
    return H;
}

static py::array_t<double> rbf_hessian_full_tiled_gemm_sym_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X,   // (N, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX,  // (N, D, M)
    double sigma, py::object tile_B_obj                                 /* int or None */
) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2D (N,M).");
    if (dX.ndim() != 3) throw std::invalid_argument("dX must be 3D (N,D,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const std::size_t N = static_cast<std::size_t>(X.shape(0));
    const std::size_t M = static_cast<std::size_t>(X.shape(1));
    if (static_cast<std::size_t>(dX.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N).");
    const std::size_t D = static_cast<std::size_t>(dX.shape(1));
    if (D == 0) throw std::invalid_argument("D must be > 0.");
    if (static_cast<std::size_t>(dX.shape(2)) != M)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (M).");

    // tile_B: default 0 means "auto"
    std::size_t tile_B = 0;
    if (!tile_B_obj.is_none()) {
        long tb = tile_B_obj.cast<long>();
        if (tb < 0) throw std::invalid_argument("tile_B must be >= 0 (0 means auto).");
        tile_B = static_cast<std::size_t>(tb);
    }

    // Number of elements in symmetric Hessian
    const std::size_t BIG = N * D;
    const std::size_t nelems = BIG * BIG;

    // Allocate aligned memory for the result
    double *Hptr = aligned_alloc_64(nelems);

    // Capsule to free the memory when Python GC runs
    auto capsule = py::capsule(Hptr, [](void *p) { aligned_free_64(p); });

    // Wrap into NumPy array (BIG x BIG)
    py::array_t<double> H(
        {static_cast<py::ssize_t>(BIG), static_cast<py::ssize_t>(BIG)},
        {static_cast<py::ssize_t>(BIG * sizeof(double)),  // row stride
         static_cast<py::ssize_t>(sizeof(double))},       // col stride
        Hptr,
        capsule
    );

    // Raw pointers
    const double *Xp = X.unchecked<2>().data(0, 0);
    const double *dXp = dX.unchecked<3>().data(0, 0, 0);

    // Call the C++ core
    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_hessian_symm(Xp, dXp, N, M, D, sigma, tile_B, Hptr);
    }

    return H;
}

static py::array_t<double> rbf_hessian_full_tiled_gemm_sym_rfp_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X,   // (N, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX,  // (N, D, M)
    double sigma, py::object tile_B_obj                                 /* int or None */
) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2D (N,M).");
    if (dX.ndim() != 3) throw std::invalid_argument("dX must be 3D (N,D,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const std::size_t N = static_cast<std::size_t>(X.shape(0));
    const std::size_t M = static_cast<std::size_t>(X.shape(1));
    if (static_cast<std::size_t>(dX.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N).");

    const std::size_t D = static_cast<std::size_t>(dX.shape(1));
    if (D == 0) throw std::invalid_argument("D must be > 0.");
    if (static_cast<std::size_t>(dX.shape(2)) != M)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (M).");

    // tile_B: default 0 means "auto"
    std::size_t tile_B = 0;
    if (!tile_B_obj.is_none()) {
        long tb = tile_B_obj.cast<long>();
        if (tb < 0) throw std::invalid_argument("tile_B must be >= 0 (0 means auto).");
        tile_B = static_cast<std::size_t>(tb);
    }

    // RFP packed size
    const std::size_t BIG = N * D;
    const std::size_t rfp_size = BIG * (BIG + 1) / 2;

    // Allocate aligned memory for RFP result
    double *Hrfp_ptr = aligned_alloc_64(rfp_size);

    // Capsule to free the memory when Python GC runs
    auto capsule = py::capsule(Hrfp_ptr, [](void *p) { aligned_free_64(p); });

    // Wrap into 1D NumPy array
    py::array_t<double> H_rfp(
        {static_cast<py::ssize_t>(rfp_size)},
        {static_cast<py::ssize_t>(sizeof(double))},
        Hrfp_ptr,
        capsule
    );

    // Raw pointers
    const double *Xp = X.unchecked<2>().data(0, 0);
    const double *dXp = dX.unchecked<3>().data(0, 0, 0);

    // Call the C++ core
    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_hessian_symm_rfp(Xp, dXp, N, M, D, sigma, tile_B, Hrfp_ptr);
    }

    return H_rfp;
}

// ---- Full combined kernel (asymmetric) ----
static py::array_t<double> kernel_gaussian_full_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X1,   // (N1, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX1,  // (N1, D1, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X2,   // (N2, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX2,  // (N2, D2, M)
    double sigma, py::object tile_B_obj
) {
    if (X1.ndim() != 2) throw std::invalid_argument("X1 must be 2D (N1,M).");
    if (dX1.ndim() != 3) throw std::invalid_argument("dX1 must be 3D (N1,D1,M).");
    if (X2.ndim() != 2) throw std::invalid_argument("X2 must be 2D (N2,M).");
    if (dX2.ndim() != 3) throw std::invalid_argument("dX2 must be 3D (N2,D2,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const std::size_t N1 = static_cast<std::size_t>(X1.shape(0));
    const std::size_t M = static_cast<std::size_t>(X1.shape(1));
    const std::size_t N2 = static_cast<std::size_t>(X2.shape(0));
    const std::size_t Mx = static_cast<std::size_t>(X2.shape(1));
    if (Mx != M) throw std::invalid_argument("X2.shape[1] must equal X1.shape[1] (M).");
    if (static_cast<std::size_t>(dX1.shape(0)) != N1)
        throw std::invalid_argument("dX1.shape[0] must equal N1.");
    if (static_cast<std::size_t>(dX2.shape(0)) != N2)
        throw std::invalid_argument("dX2.shape[0] must equal N2.");

    const std::size_t D1 = static_cast<std::size_t>(dX1.shape(1));
    const std::size_t D2 = static_cast<std::size_t>(dX2.shape(1));
    if (D1 == 0 || D2 == 0) throw std::invalid_argument("D1 and D2 must be > 0.");
    if (static_cast<std::size_t>(dX1.shape(2)) != M)
        throw std::invalid_argument("dX1.shape[2] must equal X1.shape[1] (M).");
    if (static_cast<std::size_t>(dX2.shape(2)) != M)
        throw std::invalid_argument("dX2.shape[2] must equal X2.shape[1] (M).");

    std::size_t tile_B = 0;
    if (!tile_B_obj.is_none()) {
        long tb = tile_B_obj.cast<long>();
        if (tb < 0) throw std::invalid_argument("tile_B must be >= 0.");
        tile_B = static_cast<std::size_t>(tb);
    }

    const std::size_t full_rows = N1 * (1 + D1);
    const std::size_t full_cols = N2 * (1 + D2);
    double *Kptr = aligned_alloc_64(full_rows * full_cols);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(full_rows), static_cast<py::ssize_t>(full_cols)},
        {static_cast<py::ssize_t>(full_cols * sizeof(double)),
         static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    const double *X1p = X1.unchecked<2>().data(0, 0);
    const double *dX1p = dX1.unchecked<3>().data(0, 0, 0);
    const double *X2p = X2.unchecked<2>().data(0, 0);
    const double *dX2p = dX2.unchecked<3>().data(0, 0, 0);

    {
        py::gil_scoped_release nogil;
        kf::global::
            kernel_gaussian_full(X1p, dX1p, X2p, dX2p, N1, N2, M, D1, D2, sigma, tile_B, Kptr);
    }
    return K;
}

// ---- Full combined kernel (symmetric) ----
static py::array_t<double> kernel_gaussian_full_symm_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X,   // (N, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX,  // (N, D, M)
    double sigma, py::object tile_B_obj
) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2D (N,M).");
    if (dX.ndim() != 3) throw std::invalid_argument("dX must be 3D (N,D,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const std::size_t N = static_cast<std::size_t>(X.shape(0));
    const std::size_t M = static_cast<std::size_t>(X.shape(1));
    if (static_cast<std::size_t>(dX.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal N.");
    const std::size_t D = static_cast<std::size_t>(dX.shape(1));
    if (D == 0) throw std::invalid_argument("D must be > 0.");
    if (static_cast<std::size_t>(dX.shape(2)) != M)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (M).");

    std::size_t tile_B = 0;
    if (!tile_B_obj.is_none()) {
        long tb = tile_B_obj.cast<long>();
        if (tb < 0) throw std::invalid_argument("tile_B must be >= 0.");
        tile_B = static_cast<std::size_t>(tb);
    }

    const std::size_t BIG = N * (1 + D);
    double *Kptr = aligned_alloc_64(BIG * BIG);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(BIG), static_cast<py::ssize_t>(BIG)},
        {static_cast<py::ssize_t>(BIG * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    const double *Xp = X.unchecked<2>().data(0, 0);
    const double *dXp = dX.unchecked<3>().data(0, 0, 0);

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_full_symm(Xp, dXp, N, M, D, sigma, tile_B, Kptr);
    }
    return K;
}

// ---- Full combined kernel (symmetric RFP) ----
static py::array_t<double> kernel_gaussian_full_symm_rfp_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X,   // (N, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX,  // (N, D, M)
    double sigma, py::object tile_B_obj
) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2D (N,M).");
    if (dX.ndim() != 3) throw std::invalid_argument("dX must be 3D (N,D,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const std::size_t N = static_cast<std::size_t>(X.shape(0));
    const std::size_t M = static_cast<std::size_t>(X.shape(1));
    if (static_cast<std::size_t>(dX.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal N.");
    const std::size_t D = static_cast<std::size_t>(dX.shape(1));
    if (D == 0) throw std::invalid_argument("D must be > 0.");
    if (static_cast<std::size_t>(dX.shape(2)) != M)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (M).");

    std::size_t tile_B = 0;
    if (!tile_B_obj.is_none()) {
        long tb = tile_B_obj.cast<long>();
        if (tb < 0) throw std::invalid_argument("tile_B must be >= 0.");
        tile_B = static_cast<std::size_t>(tb);
    }

    const std::size_t BIG = N * (1 + D);
    const std::size_t rfp_size = BIG * (BIG + 1) / 2;
    double *Kptr = aligned_alloc_64(rfp_size);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K_rfp(
        {static_cast<py::ssize_t>(rfp_size)},
        {static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    const double *Xp = X.unchecked<2>().data(0, 0);
    const double *dXp = dX.unchecked<3>().data(0, 0, 0);

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_full_symm_rfp(Xp, dXp, N, M, D, sigma, tile_B, Kptr);
    }
    return K_rfp;
}

// ---- J^T·α trick: compute_alpha_desc ----
static py::array_t<double> compute_alpha_desc_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> dX,    // (N, D, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> alpha  // (N, D)
) {
    if (dX.ndim() != 3) throw std::invalid_argument("dX must be 3D (N,D,M).");
    if (alpha.ndim() != 2) throw std::invalid_argument("alpha must be 2D (N,D).");

    const auto N = static_cast<std::size_t>(dX.shape(0));
    const auto D = static_cast<std::size_t>(dX.shape(1));
    const auto M = static_cast<std::size_t>(dX.shape(2));

    if (static_cast<std::size_t>(alpha.shape(0)) != N)
        throw std::invalid_argument("alpha.shape[0] must equal dX.shape[0] (N).");
    if (static_cast<std::size_t>(alpha.shape(1)) != D)
        throw std::invalid_argument("alpha.shape[1] must equal dX.shape[1] (D).");

    const double *dXp = dX.unchecked<3>().data(0, 0, 0);
    const double *alphap = alpha.unchecked<2>().data(0, 0);

    // Output (N, M)
    py::array_t<double> alpha_desc({static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(M)});
    auto ad = alpha_desc.mutable_unchecked<2>();

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_compute_alpha_desc(dXp, alphap, N, D, M, ad.mutable_data(0, 0));
    }
    return alpha_desc;
}

// ---- J^T·α trick: hessian_matvec ----
static py::array_t<double> hessian_matvec_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X_q,         // (N_q, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX_q,        // (N_q, D, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X_t,         // (N_t, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> alpha_desc,  // (N_t, M)
    double sigma
) {
    if (X_q.ndim() != 2) throw std::invalid_argument("X_q must be 2D (N_q,M).");
    if (dX_q.ndim() != 3) throw std::invalid_argument("dX_q must be 3D (N_q,D,M).");
    if (X_t.ndim() != 2) throw std::invalid_argument("X_t must be 2D (N_t,M).");
    if (alpha_desc.ndim() != 2) throw std::invalid_argument("alpha_desc must be 2D (N_t,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const auto N_q = static_cast<std::size_t>(X_q.shape(0));
    const auto M = static_cast<std::size_t>(X_q.shape(1));
    const auto N_t = static_cast<std::size_t>(X_t.shape(0));
    const auto D = static_cast<std::size_t>(dX_q.shape(1));

    if (static_cast<std::size_t>(X_t.shape(1)) != M)
        throw std::invalid_argument("X_t.shape[1] must equal X_q.shape[1] (M).");
    if (static_cast<std::size_t>(dX_q.shape(0)) != N_q)
        throw std::invalid_argument("dX_q.shape[0] must equal N_q.");
    if (static_cast<std::size_t>(dX_q.shape(2)) != M)
        throw std::invalid_argument("dX_q.shape[2] must equal M.");
    if (static_cast<std::size_t>(alpha_desc.shape(0)) != N_t)
        throw std::invalid_argument("alpha_desc.shape[0] must equal N_t.");
    if (static_cast<std::size_t>(alpha_desc.shape(1)) != M)
        throw std::invalid_argument("alpha_desc.shape[1] must equal M.");

    const double *X_qp = X_q.unchecked<2>().data(0, 0);
    const double *dX_qp = dX_q.unchecked<3>().data(0, 0, 0);
    const double *X_tp = X_t.unchecked<2>().data(0, 0);
    const double *adp = alpha_desc.unchecked<2>().data(0, 0);

    // Output (N_q, D)
    py::array_t<double> F({static_cast<py::ssize_t>(N_q), static_cast<py::ssize_t>(D)});
    auto Fv = F.mutable_unchecked<2>();

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_hessian_matvec(
            X_qp,
            dX_qp,
            X_tp,
            adp,
            N_q,
            N_t,
            M,
            D,
            sigma,
            Fv.mutable_data(0, 0)
        );
    }
    return F;
}

// ---- J^T·α trick: jacobian_t_matvec ----
static py::array_t<double> jacobian_t_matvec_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X_q,         // (N_q, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X_t,         // (N_t, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> alpha_desc,  // (N_t, M)
    double sigma
) {
    if (X_q.ndim() != 2) throw std::invalid_argument("X_q must be 2D (N_q,M).");
    if (X_t.ndim() != 2) throw std::invalid_argument("X_t must be 2D (N_t,M).");
    if (alpha_desc.ndim() != 2) throw std::invalid_argument("alpha_desc must be 2D (N_t,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const auto N_q = static_cast<std::size_t>(X_q.shape(0));
    const auto M = static_cast<std::size_t>(X_q.shape(1));
    const auto N_t = static_cast<std::size_t>(X_t.shape(0));

    if (static_cast<std::size_t>(X_t.shape(1)) != M)
        throw std::invalid_argument("X_t.shape[1] must equal X_q.shape[1] (M).");
    if (static_cast<std::size_t>(alpha_desc.shape(0)) != N_t)
        throw std::invalid_argument("alpha_desc.shape[0] must equal N_t.");
    if (static_cast<std::size_t>(alpha_desc.shape(1)) != M)
        throw std::invalid_argument("alpha_desc.shape[1] must equal M.");

    const double *X_qp = X_q.unchecked<2>().data(0, 0);
    const double *X_tp = X_t.unchecked<2>().data(0, 0);
    const double *adp = alpha_desc.unchecked<2>().data(0, 0);

    // Output (N_q,)
    py::array_t<double> E({static_cast<py::ssize_t>(N_q)});
    auto Ev = E.mutable_unchecked<1>();

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_jacobian_t_matvec(
            X_qp,
            X_tp,
            adp,
            N_q,
            N_t,
            M,
            sigma,
            Ev.mutable_data(0)
        );
    }
    return E;
}

// ---- J^T·α trick: full_matvec ----
static std::tuple<py::array_t<double>, py::array_t<double>> full_matvec_py(
    py::array_t<double, py::array::c_style | py::array::forcecast> X_q,           // (N_q, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX_q,          // (N_q, D, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> X_t,           // (N_t, M)
    py::array_t<double, py::array::c_style | py::array::forcecast> alpha_E,       // (N_t,)
    py::array_t<double, py::array::c_style | py::array::forcecast> alpha_desc_F,  // (N_t, M)
    double sigma
) {
    if (X_q.ndim() != 2) throw std::invalid_argument("X_q must be 2D (N_q,M).");
    if (dX_q.ndim() != 3) throw std::invalid_argument("dX_q must be 3D (N_q,D,M).");
    if (X_t.ndim() != 2) throw std::invalid_argument("X_t must be 2D (N_t,M).");
    if (alpha_E.ndim() != 1) throw std::invalid_argument("alpha_E must be 1D (N_t,).");
    if (alpha_desc_F.ndim() != 2) throw std::invalid_argument("alpha_desc_F must be 2D (N_t,M).");
    if (!(sigma > 0.0)) throw std::invalid_argument("sigma must be > 0.");

    const auto N_q = static_cast<std::size_t>(X_q.shape(0));
    const auto M = static_cast<std::size_t>(X_q.shape(1));
    const auto N_t = static_cast<std::size_t>(X_t.shape(0));
    const auto D = static_cast<std::size_t>(dX_q.shape(1));

    if (static_cast<std::size_t>(X_t.shape(1)) != M)
        throw std::invalid_argument("X_t.shape[1] must equal X_q.shape[1] (M).");
    if (static_cast<std::size_t>(dX_q.shape(0)) != N_q)
        throw std::invalid_argument("dX_q.shape[0] must equal N_q.");
    if (static_cast<std::size_t>(dX_q.shape(2)) != M)
        throw std::invalid_argument("dX_q.shape[2] must equal M.");
    if (static_cast<std::size_t>(alpha_E.shape(0)) != N_t)
        throw std::invalid_argument("alpha_E.shape[0] must equal N_t.");
    if (static_cast<std::size_t>(alpha_desc_F.shape(0)) != N_t)
        throw std::invalid_argument("alpha_desc_F.shape[0] must equal N_t.");
    if (static_cast<std::size_t>(alpha_desc_F.shape(1)) != M)
        throw std::invalid_argument("alpha_desc_F.shape[1] must equal M.");

    const double *X_qp = X_q.unchecked<2>().data(0, 0);
    const double *dX_qp = dX_q.unchecked<3>().data(0, 0, 0);
    const double *X_tp = X_t.unchecked<2>().data(0, 0);
    const double *aEp = alpha_E.unchecked<1>().data(0);
    const double *adFp = alpha_desc_F.unchecked<2>().data(0, 0);

    // Outputs
    py::array_t<double> E({static_cast<py::ssize_t>(N_q)});
    py::array_t<double> F({static_cast<py::ssize_t>(N_q), static_cast<py::ssize_t>(D)});
    auto Ev = E.mutable_unchecked<1>();
    auto Fv = F.mutable_unchecked<2>();

    {
        py::gil_scoped_release nogil;
        kf::global::kernel_gaussian_full_matvec(
            X_qp,
            dX_qp,
            X_tp,
            aEp,
            adFp,
            N_q,
            N_t,
            M,
            D,
            sigma,
            Ev.mutable_data(0),
            Fv.mutable_data(0, 0)
        );
    }
    return {E, F};
}

PYBIND11_MODULE(global_kernels, m) {
    m.doc() = "Global (structure-wise) Gaussian kernels via BLAS (row-major), with 64-byte aligned "
              "output buffer.";
    m.def(
        "kernel_symm",
        &kernel_symm_py,
        py::arg("X"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric Gaussian kernel matrix K[i, j] = k(X[i], X[j]).

Parameters
----------
X : ndarray, shape (n, M)
sigma : float

Returns
-------
K : ndarray, shape (n, n)
    Only the lower triangle (row-major) is filled.
)pbdoc"
    );
    m.def(
        "kernel_symm_rfp",
        &kernel_symm_rfp_py,
        py::arg("X"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric Gaussian kernel in RFP packed storage (no n x n allocation).

Parameters
----------
X : ndarray, shape (n, M)
sigma : float

Returns
-------
K_rfp : ndarray, shape (n (n + 1) / 2,)
    TRANSR='N', UPLO='U' (see kernelforge.linalg).
)pbdoc"
    );
    m.def(
        "kernel",
        &kernel_asymm_py,
        py::arg("X1"),
        py::arg("X2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Gaussian kernel matrix K[i, j] = k(X1[i], X2[j]).

Parameters
----------
X1 : ndarray, shape (n1, M)
X2 : ndarray, shape (n2, M)
sigma : float

Returns
-------
K : ndarray, shape (n1, n2)
)pbdoc"
    );
    m.def(
        "kernel_jacobian",
        &gaussian_jacobian_batch_py,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("X2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Kernel derivative with respect to the coordinates of set 1.

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X1 : ndarray, shape (n1, M)
dX1 : ndarray, shape (n1, D, M)
X2 : ndarray, shape (n2, M)
sigma : float

Returns
-------
K : ndarray, shape (n1 D, n2)
    ``K[a D + c, b] = d k(X1[a], X2[b]) / d R1[a, c]``.
)pbdoc"
    );
    m.def(
        "kernel_jacobian_t",
        &gaussian_jacobian_t_batch_py,
        py::arg("X1"),
        py::arg("X2"),
        py::arg("dX2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Kernel derivative with respect to the coordinates of set 2.

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X1 : ndarray, shape (n1, M)
X2 : ndarray, shape (n2, M)
dX2 : ndarray, shape (n2, D, M)
sigma : float

Returns
-------
K : ndarray, shape (n1, n2 D)
    ``kernel_jacobian_t(X1, X2, dX2) == kernel_jacobian(X2, dX2, X1).T``.
)pbdoc"
    );
    m.def(
        "kernel_hessian",
        &rbf_hessian_full_tiled_gemm_py,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("X2"),
        py::arg("dX2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("tile_B") = py::none(),
        R"pbdoc(
Second derivative of the kernel with respect to both coordinate sets (force-force block).

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X1 : ndarray, shape (n1, M)
dX1 : ndarray, shape (n1, D1, M)
X2 : ndarray, shape (n2, M)
dX2 : ndarray, shape (n2, D2, M)
sigma : float
tile_B : int, optional
    Training molecules per DGEMM tile (default: automatic).

Returns
-------
H : ndarray, shape (n1 D1, n2 D2)
)pbdoc"
    );
    m.def(
        "kernel_hessian_symm",
        &rbf_hessian_full_tiled_gemm_sym_py,
        py::arg("X"),
        py::arg("dX"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("tile_B") = py::none(),
        R"pbdoc(
Symmetric Hessian kernel of one set (training matrix for force-only models).

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X : ndarray, shape (n, M)
dX : ndarray, shape (n, D, M)
sigma : float
tile_B : int, optional
    Training molecules per DGEMM tile (default: automatic).

Returns
-------
H : ndarray, shape (n D, n D)
)pbdoc"
    );
    m.def(
        "kernel_hessian_symm_rfp",
        &rbf_hessian_full_tiled_gemm_sym_rfp_py,
        py::arg("X"),
        py::arg("dX"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("tile_B") = py::none(),
        R"pbdoc(
Symmetric Hessian kernel in RFP packed storage.

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X : ndarray, shape (n, M)
dX : ndarray, shape (n, D, M)
sigma : float
tile_B : int, optional
    Training molecules per DGEMM tile (default: automatic).

Returns
-------
H_rfp : ndarray, shape (n D (n D + 1) / 2,)
)pbdoc"
    );
    m.def(
        "kernel_full",
        &kernel_gaussian_full_py,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("X2"),
        py::arg("dX2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("tile_B") = py::none(),
        R"pbdoc(
Combined energy + force kernel ``[[K, J_t], [J, H]]``.

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X1 : ndarray, shape (n1, M)
dX1 : ndarray, shape (n1, D1, M)
X2 : ndarray, shape (n2, M)
dX2 : ndarray, shape (n2, D2, M)
sigma : float
tile_B : int, optional
    Training molecules per DGEMM tile (default: automatic).

Returns
-------
K : ndarray, shape (n1 (1 + D1), n2 (1 + D2))
    Blocks: [:n1, :n2] kernel, [:n1, n2:] jacobian_t, [n1:, :n2] jacobian, [n1:, n2:] hessian.
)pbdoc"
    );
    m.def(
        "kernel_full_symm",
        &kernel_gaussian_full_symm_py,
        py::arg("X"),
        py::arg("dX"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("tile_B") = py::none(),
        R"pbdoc(
Symmetric combined energy + force kernel of one set.

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X : ndarray, shape (n, M)
dX : ndarray, shape (n, D, M)
sigma : float
tile_B : int, optional
    Training molecules per DGEMM tile (default: automatic).

Returns
-------
K : ndarray, shape (n (1 + D), n (1 + D))
    Lower triangle filled.
)pbdoc"
    );
    m.def(
        "kernel_full_symm_rfp",
        &kernel_gaussian_full_symm_rfp_py,
        py::arg("X"),
        py::arg("dX"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("tile_B") = py::none(),
        R"pbdoc(
Symmetric combined energy + force kernel in RFP packed storage.

Shapes: ``X`` (n, M) descriptors, ``dX`` (n, D, M) descriptor Jacobians (D = 3 n_atoms).
The kernel is ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))``.

Parameters
----------
X : ndarray, shape (n, M)
dX : ndarray, shape (n, D, M)
sigma : float
tile_B : int, optional
    Training molecules per DGEMM tile (default: automatic).

Returns
-------
K_rfp : ndarray, shape (n (1 + D) (n (1 + D) + 1) / 2,)
)pbdoc"
    );
    m.def(
        "compute_alpha_desc",
        &compute_alpha_desc_py,
        py::arg("dX"),
        py::arg("alpha"),
        R"pbdoc(
Project force weights into descriptor space for the ``*_matvec`` predictors.

Parameters
----------
dX : ndarray, shape (n, D, M)
alpha : ndarray, shape (n, D)
    Force weights.

Returns
-------
alpha_desc : ndarray, shape (n, M)
    ``alpha_desc[b] = dX[b].T @ alpha[b]``.
)pbdoc"
    );
    m.def(
        "kernel_hessian_matvec",
        &hessian_matvec_py,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("X2"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Forces ``H(X1, X2) @ alpha_F`` without forming the Hessian kernel.

Parameters
----------
X1 : ndarray, shape (n1, M)
dX1 : ndarray, shape (n1, D, M)
X2 : ndarray, shape (n2, M)
alpha_desc : ndarray, shape (n2, M)
    From ``compute_alpha_desc(dX2, alpha_F)``.
sigma : float

Returns
-------
F : ndarray, shape (n1, D)
)pbdoc"
    );
    m.def(
        "kernel_jacobian_t_matvec",
        &jacobian_t_matvec_py,
        py::arg("X1"),
        py::arg("X2"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Energies ``J_t(X1, X2) @ alpha_F`` without forming the Jacobian kernel.

Parameters
----------
X1 : ndarray, shape (n1, M)
X2 : ndarray, shape (n2, M)
alpha_desc : ndarray, shape (n2, M)
sigma : float

Returns
-------
E : ndarray, shape (n1,)
)pbdoc"
    );
    m.def(
        "kernel_full_matvec",
        &full_matvec_py,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("X2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Energies and forces from the combined kernel without forming it.

Parameters
----------
X1 : ndarray, shape (n1, M)
dX1 : ndarray, shape (n1, D, M)
X2 : ndarray, shape (n2, M)
alpha_E : ndarray, shape (n2,)
alpha_desc : ndarray, shape (n2, M)
    From ``compute_alpha_desc(dX2, alpha_F)``.
sigma : float

Returns
-------
E : ndarray, shape (n1,)
F : ndarray, shape (n1, D)
)pbdoc"
    );
}
