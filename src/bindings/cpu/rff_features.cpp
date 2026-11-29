// C++ standard library
#include <stdexcept>

// pybind11
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// Project headers
#include "common/aligned_alloc64.hpp"
#include "core/rff/rff_features.hpp"

namespace py = pybind11;

// Forward declaration — defined in rff_elemental_bindings.cpp
void register_rff_elemental(py::module_ &m);

// Transpose dX from Python layout (N, ncoords, rep_size) to C++ internal layout
// (rep_size, N*ncoords). Allocates and returns an aligned buffer; caller must
// free it with aligned_free_64().
static double *transpose_dX(
    const double *dX, std::size_t N, std::size_t ncoords, std::size_t rep_size
) {
    const std::size_t total_grads = N * ncoords;
    double *dX_T = aligned_alloc_64(rep_size * total_grads);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t r = 0; r < rep_size; ++r) {
            for (std::size_t c = 0; c < ncoords; ++c) {
                dX_T[r * total_grads + i * ncoords + c] = dX[(i * ncoords + c) * rep_size + r];
            }
        }
    }
    return dX_T;
}

// ---- features binding ---------------------------------------------------

static py::array_t<double> py_features(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));

    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");

    double *Zptr = aligned_alloc_64(N * D);
    auto capsule = py::capsule(Zptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::features(X_arr.data(), W_arr.data(), b_arr.data(), N, rep_size, D, Zptr);
    }

    return py::array_t<double>(
        {static_cast<py::ssize_t>(N), static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(D * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Zptr,
        capsule
    );
}

// ---- gradient binding ---------------------------------------------------

static py::array_t<double> py_gradient(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &dX_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (dX_arr.ndim() != 3) throw std::invalid_argument("dX must be 3D (N, ncoords, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));
    const auto ncoords = static_cast<std::size_t>(dX_arr.shape(1));

    if (static_cast<std::size_t>(dX_arr.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N)");
    if (static_cast<std::size_t>(dX_arr.shape(2)) != rep_size)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");

    const std::size_t total_grads = N * ncoords;

    double *dX_T = transpose_dX(dX_arr.data(), N, ncoords, rep_size);

    double *Gptr = aligned_alloc_64(total_grads * D);

    {
        py::gil_scoped_release nogil;
        kf::rff::gradient(
            X_arr.data(),
            dX_T,
            W_arr.data(),
            b_arr.data(),
            N,
            rep_size,
            D,
            ncoords,
            total_grads,  // dX_T_stride = N * ncoords
            Gptr
        );
    }

    aligned_free_64(dX_T);

    // G is stored as (total_grads, D) row-major. Transpose to (D, total_grads) C-contiguous for API
    // compatibility.
    double *G_transposed = aligned_alloc_64(D * total_grads);

    // Transpose: G_transposed[d, i] = Gptr[i, d]
    for (std::size_t i = 0; i < total_grads; ++i) {
        for (std::size_t d = 0; d < D; ++d) {
            G_transposed[d * total_grads + i] = Gptr[i * D + d];
        }
    }

    aligned_free_64(Gptr);

    auto capsule = py::capsule(G_transposed, [](void *p) { aligned_free_64(p); });

    return py::array_t<double>(
        {static_cast<py::ssize_t>(D), static_cast<py::ssize_t>(total_grads)},
        {static_cast<py::ssize_t>(total_grads * sizeof(double)),
         static_cast<py::ssize_t>(sizeof(double))},
        G_transposed,
        capsule
    );
}

// ---- full binding -------------------------------------------------------

static py::array_t<double> py_full(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &dX_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (dX_arr.ndim() != 3) throw std::invalid_argument("dX must be 3D (N, ncoords, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));
    const auto ncoords = static_cast<std::size_t>(dX_arr.shape(1));

    if (static_cast<std::size_t>(dX_arr.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N)");
    if (static_cast<std::size_t>(dX_arr.shape(2)) != rep_size)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");

    const std::size_t total_grads = N * ncoords;
    const std::size_t total_rows = N + total_grads;

    double *dX_T = transpose_dX(dX_arr.data(), N, ncoords, rep_size);

    double *Zptr = aligned_alloc_64(total_rows * D);
    auto capsule = py::capsule(Zptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::full(
            X_arr.data(),
            dX_T,
            W_arr.data(),
            b_arr.data(),
            N,
            rep_size,
            D,
            ncoords,
            total_grads,  // dX_T_stride = N * ncoords
            Zptr
        );
    }

    aligned_free_64(dX_T);

    return py::array_t<double>(
        {static_cast<py::ssize_t>(total_rows), static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(D * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Zptr,
        capsule
    );
}

// ---- gramian binding -----------------------------------------------

static py::tuple py_gramian(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &Y_arr,
    std::size_t chunk_size
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");
    if (Y_arr.ndim() != 1) throw std::invalid_argument("Y must be 1D (N,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));

    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");
    if (static_cast<std::size_t>(Y_arr.shape(0)) != N)
        throw std::invalid_argument("Y.shape[0] must equal X.shape[0] (N)");

    double *ZtZ_ptr = aligned_alloc_64(D * D);
    double *ZtY_ptr = aligned_alloc_64(D);
    auto cap_gram = py::capsule(ZtZ_ptr, [](void *p) { aligned_free_64(p); });
    auto cap_proj = py::capsule(ZtY_ptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::gramian(
            X_arr.data(),
            W_arr.data(),
            b_arr.data(),
            Y_arr.data(),
            N,
            rep_size,
            D,
            chunk_size,
            ZtZ_ptr,
            ZtY_ptr
        );
    }

    auto ZtZ_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D), static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(D * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        ZtZ_ptr,
        cap_gram
    );

    auto ZtY_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(sizeof(double))},
        ZtY_ptr,
        cap_proj
    );

    return py::make_tuple(ZtZ_out, ZtY_out);
}

// ---- gradient_gramian binding --------------------------------------

static py::tuple py_gradient_gramian(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &dX_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &F_arr,
    std::size_t chunk_size
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (dX_arr.ndim() != 3) throw std::invalid_argument("dX must be 3D (N, ncoords, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");
    if (F_arr.ndim() != 1) throw std::invalid_argument("F must be 1D (N*ncoords,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));
    const auto ncoords = static_cast<std::size_t>(dX_arr.shape(1));

    if (static_cast<std::size_t>(dX_arr.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N)");
    if (static_cast<std::size_t>(dX_arr.shape(2)) != rep_size)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");

    const std::size_t total_grads = N * ncoords;
    if (static_cast<std::size_t>(F_arr.shape(0)) != total_grads)
        throw std::invalid_argument(
            "F.shape[0] must equal N * ncoords = " + std::to_string(total_grads)
        );

    double *dX_T = transpose_dX(dX_arr.data(), N, ncoords, rep_size);

    double *GtG_ptr = aligned_alloc_64(D * D);
    double *GtF_ptr = aligned_alloc_64(D);
    auto cap_gram = py::capsule(GtG_ptr, [](void *p) { aligned_free_64(p); });
    auto cap_proj = py::capsule(GtF_ptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::gradient_gramian(
            X_arr.data(),
            dX_T,
            W_arr.data(),
            b_arr.data(),
            F_arr.data(),
            N,
            rep_size,
            D,
            ncoords,
            chunk_size,
            total_grads,  // dX_T_stride = N * ncoords
            GtG_ptr,
            GtF_ptr
        );
    }

    aligned_free_64(dX_T);

    auto GtG_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D), static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(D * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        GtG_ptr,
        cap_gram
    );

    auto GtF_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(sizeof(double))},
        GtF_ptr,
        cap_proj
    );

    return py::make_tuple(GtG_out, GtF_out);
}

// ---- full_gramian binding ------------------------------------------

static py::tuple py_full_gramian(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &dX_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &Y_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &F_arr,
    std::size_t energy_chunk, std::size_t gradient_chunk
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (dX_arr.ndim() != 3) throw std::invalid_argument("dX must be 3D (N, ncoords, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");
    if (Y_arr.ndim() != 1) throw std::invalid_argument("Y must be 1D (N,)");
    if (F_arr.ndim() != 1) throw std::invalid_argument("F must be 1D (N*ncoords,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));
    const auto ncoords = static_cast<std::size_t>(dX_arr.shape(1));

    if (static_cast<std::size_t>(dX_arr.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N)");
    if (static_cast<std::size_t>(dX_arr.shape(2)) != rep_size)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");
    if (static_cast<std::size_t>(Y_arr.shape(0)) != N)
        throw std::invalid_argument("Y.shape[0] must equal X.shape[0] (N)");

    const std::size_t total_grads = N * ncoords;
    if (static_cast<std::size_t>(F_arr.shape(0)) != total_grads)
        throw std::invalid_argument(
            "F.shape[0] must equal N * ncoords = " + std::to_string(total_grads)
        );

    double *dX_T = transpose_dX(dX_arr.data(), N, ncoords, rep_size);

    double *ZtZ_ptr = aligned_alloc_64(D * D);
    double *ZtY_ptr = aligned_alloc_64(D);
    auto cap_gram = py::capsule(ZtZ_ptr, [](void *p) { aligned_free_64(p); });
    auto cap_proj = py::capsule(ZtY_ptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::full_gramian(
            X_arr.data(),
            dX_T,
            W_arr.data(),
            b_arr.data(),
            Y_arr.data(),
            F_arr.data(),
            N,
            rep_size,
            D,
            ncoords,
            energy_chunk,
            gradient_chunk,
            total_grads,  // dX_T_stride = N * ncoords
            ZtZ_ptr,
            ZtY_ptr
        );
    }

    aligned_free_64(dX_T);

    auto ZtZ_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D), static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(D * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        ZtZ_ptr,
        cap_gram
    );

    auto ZtY_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(sizeof(double))},
        ZtY_ptr,
        cap_proj
    );

    return py::make_tuple(ZtZ_out, ZtY_out);
}

// ---- gramian_rfp binding -------------------------------------------

static py::tuple py_gramian_rfp(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &Y_arr,
    std::size_t chunk_size
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");
    if (Y_arr.ndim() != 1) throw std::invalid_argument("Y must be 1D (N,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));

    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");
    if (static_cast<std::size_t>(Y_arr.shape(0)) != N)
        throw std::invalid_argument("Y.shape[0] must equal X.shape[0] (N)");

    const std::size_t nt = D * (D + 1) / 2;
    double *ZtZ_rfp_ptr = aligned_alloc_64(nt);
    double *ZtY_ptr = aligned_alloc_64(D);
    auto cap_rfp = py::capsule(ZtZ_rfp_ptr, [](void *p) { aligned_free_64(p); });
    auto cap_proj = py::capsule(ZtY_ptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::gramian_rfp(
            X_arr.data(),
            W_arr.data(),
            b_arr.data(),
            Y_arr.data(),
            N,
            rep_size,
            D,
            chunk_size,
            ZtZ_rfp_ptr,
            ZtY_ptr
        );
    }

    auto ZtZ_rfp_out = py::array_t<double>(
        {static_cast<py::ssize_t>(nt)},
        {static_cast<py::ssize_t>(sizeof(double))},
        ZtZ_rfp_ptr,
        cap_rfp
    );

    auto ZtY_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(sizeof(double))},
        ZtY_ptr,
        cap_proj
    );

    return py::make_tuple(ZtZ_rfp_out, ZtY_out);
}

// ---- gradient_gramian_rfp binding ----------------------------------

static py::tuple py_gradient_gramian_rfp(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &dX_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &F_arr,
    std::size_t chunk_size
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (dX_arr.ndim() != 3) throw std::invalid_argument("dX must be 3D (N, ncoords, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");
    if (F_arr.ndim() != 1) throw std::invalid_argument("F must be 1D (N*ncoords,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));
    const auto ncoords = static_cast<std::size_t>(dX_arr.shape(1));

    if (static_cast<std::size_t>(dX_arr.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N)");
    if (static_cast<std::size_t>(dX_arr.shape(2)) != rep_size)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");

    const std::size_t total_grads = N * ncoords;
    if (static_cast<std::size_t>(F_arr.shape(0)) != total_grads)
        throw std::invalid_argument(
            "F.shape[0] must equal N * ncoords = " + std::to_string(total_grads)
        );

    double *dX_T = transpose_dX(dX_arr.data(), N, ncoords, rep_size);

    const std::size_t nt = D * (D + 1) / 2;
    double *GtG_rfp_ptr = aligned_alloc_64(nt);
    double *GtF_ptr = aligned_alloc_64(D);
    auto cap_rfp = py::capsule(GtG_rfp_ptr, [](void *p) { aligned_free_64(p); });
    auto cap_proj = py::capsule(GtF_ptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::gradient_gramian_rfp(
            X_arr.data(),
            dX_T,
            W_arr.data(),
            b_arr.data(),
            F_arr.data(),
            N,
            rep_size,
            D,
            ncoords,
            chunk_size,
            total_grads,  // dX_T_stride = N * ncoords
            GtG_rfp_ptr,
            GtF_ptr
        );
    }

    aligned_free_64(dX_T);

    auto GtG_rfp_out = py::array_t<double>(
        {static_cast<py::ssize_t>(nt)},
        {static_cast<py::ssize_t>(sizeof(double))},
        GtG_rfp_ptr,
        cap_rfp
    );

    auto GtF_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(sizeof(double))},
        GtF_ptr,
        cap_proj
    );

    return py::make_tuple(GtG_rfp_out, GtF_out);
}

// ---- full_gramian_rfp binding --------------------------------------

static py::tuple py_full_gramian_rfp(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &X_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &dX_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &W_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &b_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &Y_arr,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &F_arr,
    std::size_t energy_chunk, std::size_t gradient_chunk
) {
    if (X_arr.ndim() != 2) throw std::invalid_argument("X must be 2D (N, rep_size)");
    if (dX_arr.ndim() != 3) throw std::invalid_argument("dX must be 3D (N, ncoords, rep_size)");
    if (W_arr.ndim() != 2) throw std::invalid_argument("W must be 2D (rep_size, D)");
    if (b_arr.ndim() != 1) throw std::invalid_argument("b must be 1D (D,)");
    if (Y_arr.ndim() != 1) throw std::invalid_argument("Y must be 1D (N,)");
    if (F_arr.ndim() != 1) throw std::invalid_argument("F must be 1D (N*ncoords,)");

    const auto N = static_cast<std::size_t>(X_arr.shape(0));
    const auto rep_size = static_cast<std::size_t>(X_arr.shape(1));
    const auto D = static_cast<std::size_t>(b_arr.shape(0));
    const auto ncoords = static_cast<std::size_t>(dX_arr.shape(1));

    if (static_cast<std::size_t>(dX_arr.shape(0)) != N)
        throw std::invalid_argument("dX.shape[0] must equal X.shape[0] (N)");
    if (static_cast<std::size_t>(dX_arr.shape(2)) != rep_size)
        throw std::invalid_argument("dX.shape[2] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(0)) != rep_size)
        throw std::invalid_argument("W.shape[0] must equal X.shape[1] (rep_size)");
    if (static_cast<std::size_t>(W_arr.shape(1)) != D)
        throw std::invalid_argument("W.shape[1] must equal b.shape[0] (D)");
    if (static_cast<std::size_t>(Y_arr.shape(0)) != N)
        throw std::invalid_argument("Y.shape[0] must equal X.shape[0] (N)");

    const std::size_t total_grads = N * ncoords;
    if (static_cast<std::size_t>(F_arr.shape(0)) != total_grads)
        throw std::invalid_argument(
            "F.shape[0] must equal N * ncoords = " + std::to_string(total_grads)
        );

    double *dX_T = transpose_dX(dX_arr.data(), N, ncoords, rep_size);

    const std::size_t nt = D * (D + 1) / 2;
    double *ZtZ_rfp_ptr = aligned_alloc_64(nt);
    double *ZtY_ptr = aligned_alloc_64(D);
    auto cap_rfp = py::capsule(ZtZ_rfp_ptr, [](void *p) { aligned_free_64(p); });
    auto cap_proj = py::capsule(ZtY_ptr, [](void *p) { aligned_free_64(p); });

    {
        py::gil_scoped_release nogil;
        kf::rff::full_gramian_rfp(
            X_arr.data(),
            dX_T,
            W_arr.data(),
            b_arr.data(),
            Y_arr.data(),
            F_arr.data(),
            N,
            rep_size,
            D,
            ncoords,
            energy_chunk,
            gradient_chunk,
            total_grads,  // dX_T_stride = N * ncoords
            ZtZ_rfp_ptr,
            ZtY_ptr
        );
    }

    aligned_free_64(dX_T);

    auto ZtZ_rfp_out = py::array_t<double>(
        {static_cast<py::ssize_t>(nt)},
        {static_cast<py::ssize_t>(sizeof(double))},
        ZtZ_rfp_ptr,
        cap_rfp
    );

    auto ZtY_out = py::array_t<double>(
        {static_cast<py::ssize_t>(D)},
        {static_cast<py::ssize_t>(sizeof(double))},
        ZtY_ptr,
        cap_proj
    );

    return py::make_tuple(ZtZ_rfp_out, ZtY_out);
}

// ---- Module definition ------------------------------------------------------

PYBIND11_MODULE(rff, m) {
    m.doc() = "Random Fourier Features (Kitchen Sinks) module";

    m.def(
        "features",
        &py_features,
        py::arg("X"),
        py::arg("W"),
        py::arg("b"),
        R"pbdoc(
Random Fourier features ``Phi = sqrt(2/D) cos(X W + b)``.

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)

Returns
-------
Phi : ndarray, shape (n, D)
)pbdoc"
    );

    m.def(
        "gradient",
        &py_gradient,
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        R"pbdoc(
Jacobian of the features with respect to the coordinates.

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
dX : ndarray, shape (n, n_coords, rep_size)

Returns
-------
G : ndarray, shape (D, n n_coords)
)pbdoc"
    );

    m.def(
        "full",
        &py_full,
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        R"pbdoc(
Stacked features and feature Jacobians (energy + force design matrix).

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
dX : ndarray, shape (n, n_coords, rep_size)

Returns
-------
Phi_full : ndarray, shape (n (1 + n_coords), D)
)pbdoc"
    );

    m.def(
        "gramian",
        &py_gramian,
        py::arg("X"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::kw_only(),
        py::arg("chunk_size") = 8192,
        R"pbdoc(
Normal equations ``Phi^T Phi`` and ``Phi^T Y`` (energies).

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
Y : ndarray, shape (n,)
    Energies.
chunk_size : int
    Rows per GEMM chunk (memory/speed trade-off).

Returns
-------
ZtZ : ndarray, shape (D, D)
ZtY : ndarray, shape (D,)
)pbdoc"
    );

    m.def(
        "gradient_gramian",
        &py_gradient_gramian,
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        py::arg("dY"),
        py::kw_only(),
        py::arg("chunk_size") = 256,
        R"pbdoc(
Normal equations from the feature Jacobians and gradient labels dY.

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
dX : ndarray, shape (n, n_coords, rep_size)
dY : ndarray, shape (n n_coords,)
    Gradient labels dE/dR (flattened); for the energy model Z . w these are minus the forces.
chunk_size : int
    Rows per GEMM chunk (memory/speed trade-off).

Returns
-------
GtG : ndarray, shape (D, D)
GtdY : ndarray, shape (D,)
)pbdoc"
    );

    m.def(
        "full_gramian",
        &py_full_gramian,
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::arg("dY"),
        py::kw_only(),
        py::arg("energy_chunk") = 8192,
        py::arg("gradient_chunk") = 256,
        R"pbdoc(
Normal equations for joint energy + force training.

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
dX : ndarray, shape (n, n_coords, rep_size)
Y : ndarray, shape (n,)
    Energies.
dY : ndarray, shape (n n_coords,)
    Gradient labels dE/dR (flattened); for the energy model Z . w these are minus the forces.
energy_chunk, gradient_chunk : int
    Rows per GEMM chunk for the energy / gradient parts.

Returns
-------
A : ndarray, shape (D, D)
rhs : ndarray, shape (D,)
)pbdoc"
    );

    m.def(
        "gramian_rfp",
        &py_gramian_rfp,
        py::arg("X"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::kw_only(),
        py::arg("chunk_size") = 8192,
        R"pbdoc(
``gramian`` with the (D, D) matrix in RFP packed storage (TRANSR='N', UPLO='U').

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
Y : ndarray, shape (n,)
    Energies.
chunk_size : int
    Rows per GEMM chunk (memory/speed trade-off).

Returns
-------
ZtZ_rfp : ndarray, shape (D (D + 1) / 2,)
ZtY : ndarray, shape (D,)
)pbdoc"
    );

    m.def(
        "gradient_gramian_rfp",
        &py_gradient_gramian_rfp,
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        py::arg("dY"),
        py::kw_only(),
        py::arg("chunk_size") = 256,
        R"pbdoc(
``gradient_gramian`` with the matrix in RFP packed storage.

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
dX : ndarray, shape (n, n_coords, rep_size)
dY : ndarray, shape (n n_coords,)
    Gradient labels dE/dR (flattened); for the energy model Z . w these are minus the forces.
chunk_size : int
    Rows per GEMM chunk (memory/speed trade-off).

Returns
-------
GtG_rfp : ndarray, shape (D (D + 1) / 2,)
GtdY : ndarray, shape (D,)
)pbdoc"
    );

    m.def(
        "full_gramian_rfp",
        &py_full_gramian_rfp,
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::arg("dY"),
        py::kw_only(),
        py::arg("energy_chunk") = 8192,
        py::arg("gradient_chunk") = 256,
        R"pbdoc(
``full_gramian`` with the matrix in RFP packed storage.

Parameters
----------
X : ndarray, shape (n, rep_size)
W : ndarray, shape (rep_size, D)
b : ndarray, shape (D,)
dX : ndarray, shape (n, n_coords, rep_size)
Y : ndarray, shape (n,)
    Energies.
dY : ndarray, shape (n n_coords,)
    Gradient labels dE/dR (flattened); for the energy model Z . w these are minus the forces.
energy_chunk, gradient_chunk : int
    Rows per GEMM chunk for the energy / gradient parts.

Returns
-------
A_rfp : ndarray, shape (D (D + 1) / 2,)
rhs : ndarray, shape (D,)
)pbdoc"
    );

    // Elemental functions registered from rff_elemental_bindings.cpp
    register_rff_elemental(m);
}
