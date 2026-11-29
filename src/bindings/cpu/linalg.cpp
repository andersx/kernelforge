// kernelforge._ext.linalg — dense and RFP linear algebra on top of LAPACK.

#include "core/linalg/linalg.hpp"

#include "bindings/cpu/binding_utils.hpp"
#include "common/blas_config.hpp"
#include "common/blas_int.hpp"

#include <cmath>
#include <cstring>
#include <string>

namespace py = pybind11;
using kf::bindings::DArray;

namespace {

char parse_flag(const std::string &s, const char *name, const char *allowed) {
    kf::bindings::require(s.size() == 1, std::string(name) + " must be one of '" + allowed + "'");
    const char c = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
    kf::bindings::require(
        std::strchr(allowed, c) != nullptr,
        std::string(name) + " must be one of '" + allowed + "'"
    );
    return c;
}

// Writable float64 C-contiguous view of `a`: the array itself when overwrite is allowed
// and no conversion is needed, otherwise a private copy.
DArray writable(const DArray &a, bool overwrite) {
    if (overwrite && a.writeable()) return a;
    DArray copy(a.request().shape);
    std::memcpy(copy.mutable_data(), a.data(), static_cast<std::size_t>(a.nbytes()));
    return copy;
}

py::array_t<double> solve_cholesky(
    const DArray &K_in, const DArray &y, double l2, bool overwrite_K
) {
    kf::bindings::check_shape(K_in, "K", {-1, -1}, "(n, n)");
    const auto n = K_in.shape(0);
    kf::bindings::require(K_in.shape(1) == n, "K must be square (n, n)");
    kf::bindings::check_shape(y, "y", {n}, "(n,)");
    DArray K = writable(K_in, overwrite_K);
    auto alpha = kf::bindings::aligned_array({n});
    double *Kp = K.mutable_data();
    double *ap = alpha.mutable_data();
    {
        py::gil_scoped_release nogil;
        kf::linalg::solve_cholesky(Kp, y.data(), static_cast<blas_int>(n), ap, l2);
    }
    return alpha;
}

py::array_t<double> solve_cholesky_rfp(
    const DArray &K_rfp_in, const DArray &y, double l2, bool overwrite_K
) {
    kf::bindings::check_shape(y, "y", {-1}, "(n,)");
    const auto n = y.shape(0);
    kf::bindings::check_shape(K_rfp_in, "K_rfp", {n * (n + 1) / 2}, "(n*(n+1)/2,)");
    DArray K = writable(K_rfp_in, overwrite_K);
    auto alpha = kf::bindings::aligned_array({n});
    double *Kp = K.mutable_data();
    double *ap = alpha.mutable_data();
    {
        py::gil_scoped_release nogil;
        kf::linalg::solve_cholesky_rfp(Kp, y.data(), static_cast<blas_int>(n), ap, l2, 'U', 'N');
    }
    return alpha;
}

// A row-major symmetric matrix viewed as column-major is the same matrix, so the raw
// buffer goes straight to LAPACK and `uplo` keeps its LAPACK meaning.
py::array_t<double> full_to_rfp(
    const DArray &A, const std::string &uplo, const std::string &transr
) {
    kf::bindings::check_shape(A, "A", {-1, -1}, "(n, n)");
    const auto n = A.shape(0);
    kf::bindings::require(A.shape(1) == n, "A must be square (n, n)");
    const char u = parse_flag(uplo, "uplo", "UL");
    const char t = parse_flag(transr, "transr", "NT");
    auto out = kf::bindings::aligned_array({n * (n + 1) / 2});
    double *op = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        const auto nb = static_cast<blas_int>(n);
        kf::linalg::full_to_rfp(t, u, nb, A.data(), nb, op);
    }
    return out;
}

py::array_t<double> rfp_to_full(
    const DArray &A_rfp, py::ssize_t n, const std::string &uplo, const std::string &transr
) {
    kf::bindings::require(n > 0, "n must be > 0");
    kf::bindings::check_shape(A_rfp, "A_rfp", {n * (n + 1) / 2}, "(n*(n+1)/2,)");
    const char u = parse_flag(uplo, "uplo", "UL");
    const char t = parse_flag(transr, "transr", "NT");
    auto out = kf::bindings::aligned_array({n, n});
    double *op = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        const auto nb = static_cast<blas_int>(n);
        kf::linalg::rfp_to_full(t, u, nb, A_rfp.data(), op, nb);
    }
    return out;
}

template <class Solver>
py::array_t<double> least_squares(const DArray &A, const DArray &y, Solver &&solve) {
    kf::bindings::check_shape(A, "A", {-1, -1}, "(m, n)");
    kf::bindings::check_shape(y, "y", {A.shape(0)}, "(m,) with m = A.shape[0]");
    const auto m = A.shape(0), n = A.shape(1);
    auto x = kf::bindings::aligned_array({n});
    double *xp = x.mutable_data();
    {
        py::gil_scoped_release nogil;
        solve(A.data(), y.data(), static_cast<blas_int>(m), static_cast<blas_int>(n), xp);
    }
    return x;
}

double condition_number(const DArray &A) {
    kf::bindings::check_shape(A, "A", {-1, -1}, "(n, n)");
    kf::bindings::require(A.shape(1) == A.shape(0), "A must be square (n, n)");
    py::gil_scoped_release nogil;
    return kf::linalg::condition_number_ge(A.data(), static_cast<blas_int>(A.shape(0)));
}

std::string blas_info() {
#if defined(__APPLE__)
    const std::string backend = "Apple Accelerate";
#elif defined(KF_USE_MKL)
    const std::string backend = "Intel MKL";
#else
    const std::string backend = "OpenBLAS";
#endif
#ifdef KF_BLAS_ILP64
    return backend + " ILP64";
#else
    return backend + " LP64";
#endif
}

}  // namespace

PYBIND11_MODULE(linalg, m) {
    m.doc() = "Dense and RFP (Rectangular Full Packed) linear algebra on LAPACK.";
    kf::bindings::register_linalg_error();

    m.def(
        "solve_cholesky",
        &solve_cholesky,
        py::arg("K"),
        py::arg("y"),
        py::kw_only(),
        py::arg("l2") = 0.0,
        py::arg("overwrite_K") = false,
        R"pbdoc(
Solve ``(K + l2 I) alpha = y`` for symmetric positive-definite ``K`` (Cholesky).

Parameters
----------
K : ndarray, shape (n, n)
    Symmetric positive-definite matrix.
y : ndarray, shape (n,)
l2 : float, default 0.0
    Added to the diagonal before factorisation.
overwrite_K : bool, default False
    Allow ``K`` to be overwritten by its factor (saves a copy of an n x n array).

Returns
-------
alpha : ndarray, shape (n,)

Raises
------
LinAlgError
    If ``K + l2 I`` is not positive definite.
)pbdoc"
    );

    m.def(
        "solve_cholesky_rfp",
        &solve_cholesky_rfp,
        py::arg("K_rfp"),
        py::arg("y"),
        py::kw_only(),
        py::arg("l2") = 0.0,
        py::arg("overwrite_K") = false,
        R"pbdoc(
Solve ``(K + l2 I) alpha = y`` with ``K`` in RFP packed storage (TRANSR='N', UPLO='U').

This is the layout produced by every ``*_symm_rfp`` kernel.

Parameters
----------
K_rfp : ndarray, shape (n*(n+1)/2,)
y : ndarray, shape (n,)
l2 : float, default 0.0
overwrite_K : bool, default False
    Allow ``K_rfp`` to be overwritten by its Cholesky factor.

Returns
-------
alpha : ndarray, shape (n,)

Raises
------
LinAlgError
    If ``K + l2 I`` is not positive definite.
)pbdoc"
    );

    m.def(
        "full_to_rfp",
        &full_to_rfp,
        py::arg("A"),
        py::kw_only(),
        py::arg("uplo") = "U",
        py::arg("transr") = "N",
        R"pbdoc(
Pack a symmetric matrix into RFP storage.

``uplo`` / ``transr`` are LAPACK flags (column-major meaning); the defaults give the
layout produced by the ``*_symm_rfp`` kernels, so ``full_to_rfp(K)`` matches them.

Parameters
----------
A : ndarray, shape (n, n)
    Symmetric matrix. Only one triangle is read (for ``uplo='U'`` that is the lower
    triangle in NumPy row-major indexing).

Returns
-------
A_rfp : ndarray, shape (n*(n+1)/2,)
)pbdoc"
    );

    m.def(
        "rfp_to_full",
        &rfp_to_full,
        py::arg("A_rfp"),
        py::arg("n"),
        py::kw_only(),
        py::arg("uplo") = "U",
        py::arg("transr") = "N",
        R"pbdoc(
Unpack RFP storage into a full symmetric (n, n) matrix (inverse of ``full_to_rfp``).
)pbdoc"
    );

    m.def(
        "solve_qr",
        [](const DArray &A, const DArray &y) {
            return least_squares(
                A,
                y,
                [](const double *a, const double *b, blas_int mm, blas_int nn, double *x) {
                    kf::linalg::solve_qr(a, b, mm, nn, x);
                }
            );
        },
        py::arg("A"),
        py::arg("y"),
        R"pbdoc(
Least squares ``min ||A x - y||`` (or minimum-norm solution if underdetermined) via QR/LQ.

``A`` (m, n) must have full rank; raises LinAlgError otherwise (use ``solve_svd``).
)pbdoc"
    );

    m.def(
        "solve_svd",
        [](const DArray &A, const DArray &y, double rcond) {
            return least_squares(
                A,
                y,
                [rcond](const double *a, const double *b, blas_int mm, blas_int nn, double *x) {
                    kf::linalg::solve_svd(a, b, mm, nn, x, rcond);
                }
            );
        },
        py::arg("A"),
        py::arg("y"),
        py::kw_only(),
        py::arg("rcond") = 0.0,
        R"pbdoc(
Least squares via divide-and-conquer SVD (handles rank-deficient ``A``).

Singular values below ``rcond * sigma_max`` are treated as zero (``rcond=0`` uses
machine epsilon).
)pbdoc"
    );

    m.def(
        "condition_number",
        &condition_number,
        py::arg("A"),
        "1-norm condition number of a square matrix (LU based). An exactly singular matrix gives "
        "inf where LAPACK reports the zero pivot (MKL); OpenBLAS and Accelerate return a very "
        "large finite value instead."
    );

    m.def("blas_info", &blas_info, "BLAS backend and integer width, e.g. 'Intel MKL ILP64'.");
}
