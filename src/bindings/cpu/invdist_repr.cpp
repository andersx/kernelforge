// kernelforge._ext.invdist_repr — inverse-distance descriptors and Jacobians.

#include "core/representations/invdist_repr.hpp"

#include "bindings/cpu/binding_utils.hpp"

#include <cstddef>

namespace py = pybind11;
using kf::bindings::DArray;

namespace {

struct Batch {
    py::ssize_t n_mol;  // 1 for a single molecule
    py::ssize_t n_atoms;
    bool batched;
};

Batch parse_R(const DArray &R) {
    if (R.ndim() == 2) {
        kf::bindings::check_shape(R, "R", {-1, 3}, "(n_atoms, 3)");
        kf::bindings::require(R.shape(0) >= 2, "R needs at least 2 atoms");
        return {1, R.shape(0), false};
    }
    kf::bindings::check_shape(R, "R", {-1, -1, 3}, "(n_mol, n_atoms, 3)");
    kf::bindings::require(R.shape(1) >= 2, "R needs at least 2 atoms");
    return {R.shape(0), R.shape(1), true};
}

py::array_t<double> generate(const DArray &R, double eps) {
    const Batch b = parse_R(R);
    const auto N = static_cast<std::size_t>(b.n_atoms);
    const auto M = static_cast<py::ssize_t>(kf::invdist::num_pairs(N));
    auto X =
        b.batched ? kf::bindings::aligned_array({b.n_mol, M}) : kf::bindings::aligned_array({M});
    const double *Rp = R.data();
    double *Xp = X.mutable_data();
    {
        py::gil_scoped_release nogil;
#pragma omp parallel for schedule(static) if (b.n_mol > 16)
        for (py::ssize_t i = 0; i < b.n_mol; ++i) {
            kf::invdist::inverse_distance_upper(Rp + i * 3 * b.n_atoms, N, eps, Xp + i * M);
        }
    }
    return X;
}

py::tuple generate_with_gradients(const DArray &R, double eps) {
    const Batch b = parse_R(R);
    const auto N = static_cast<std::size_t>(b.n_atoms);
    const auto M = static_cast<py::ssize_t>(kf::invdist::num_pairs(N));
    const py::ssize_t D = 3 * b.n_atoms;
    auto X =
        b.batched ? kf::bindings::aligned_array({b.n_mol, M}) : kf::bindings::aligned_array({M});
    auto dX = b.batched ? kf::bindings::aligned_array({b.n_mol, D, M})
                        : kf::bindings::aligned_array({D, M});
    const double *Rp = R.data();
    double *Xp = X.mutable_data();
    double *dXp = dX.mutable_data();
    {
        py::gil_scoped_release nogil;
#pragma omp parallel for schedule(static) if (b.n_mol > 16)
        for (py::ssize_t i = 0; i < b.n_mol; ++i) {
            kf::invdist::inverse_distance_upper_and_jacobian(
                Rp + i * 3 * b.n_atoms,
                N,
                eps,
                Xp + i * M,
                dXp + i * D * M
            );
        }
    }
    return py::make_tuple(X, dX);
}

}  // namespace

PYBIND11_MODULE(invdist_repr, m) {
    m.doc() = "Inverse-distance descriptors (strict upper triangle of 1/r_ij) and Jacobians.";

    m.def(
        "n_pairs",
        [](std::size_t n_atoms) { return kf::invdist::num_pairs(n_atoms); },
        py::arg("n_atoms"),
        "Number of atom pairs M = n_atoms * (n_atoms - 1) / 2 (descriptor length)."
    );
    m.def(
        "pair_index",
        [](std::size_t i, std::size_t j, std::size_t n_atoms) {
            kf::bindings::require(i < j && j < n_atoms, "pair_index requires 0 <= i < j < n_atoms");
            return kf::invdist::pair_to_index(i, j, n_atoms);
        },
        py::arg("i"),
        py::arg("j"),
        py::arg("n_atoms"),
        "Position of pair (i, j), i < j, in the descriptor."
    );
    m.def(
        "generate",
        &generate,
        py::arg("R"),
        py::kw_only(),
        py::arg("eps") = 1e-12,
        R"pbdoc(
Inverse-distance descriptor ``x_k = 1 / r_ij`` over the strict upper triangle (i < j).

Parameters
----------
R : ndarray, shape (n_atoms, 3) or (n_mol, n_atoms, 3)
    Cartesian coordinates (all molecules must have the same atom count).
eps : float, default 1e-12
    Distance floor: ``r_ij`` is clamped to at least ``eps``.

Returns
-------
X : ndarray, shape (M,) or (n_mol, M), M = n_atoms (n_atoms - 1) / 2
)pbdoc"
    );
    m.def(
        "generate_with_gradients",
        &generate_with_gradients,
        py::arg("R"),
        py::kw_only(),
        py::arg("eps") = 1e-12,
        R"pbdoc(
Inverse-distance descriptor and its Jacobian with respect to the coordinates.

Returns
-------
X : ndarray, shape (M,) or (n_mol, M)
dX : ndarray, shape (3 n_atoms, M) or (n_mol, 3 n_atoms, M)
    ``dX[..., 3a + c, k] = d x_k / d R[a, c]`` (the ``dX`` layout of the global kernels).
)pbdoc"
    );
}
