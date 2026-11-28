// cuda_invdist_repr_bindings.cpp — pybind11 bindings for GPU invdist representation

#include "cuda/representations/invdist_repr.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(cuda_invdist_repr, m) {
    m.doc() = "CUDA inverse-distance descriptors (private; use "
              "kernelforge.cuda.representations.invdist).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "generate",
        kf::cuda::bindings::entry(&kf::cuda::invdist::inverse_distance_upper_cuda),
        py::arg("R"),
        py::arg("n_atoms"),
        py::kw_only(),
        py::arg("eps") = 1e-12f,
        "Compute batched inverse-distance representation on GPU.\n\n"
        "Parameters\n"
        "----------\n"
        "coords : torch.Tensor, shape (nm, n_atoms, 3), float32, CUDA\n"
        "    Batched Cartesian coordinates.  All molecules must have the same n_atoms.\n"
        "n_atoms : int\n"
        "    Number of atoms per molecule.\n"
        "eps : float, default 1e-6\n"
        "    Distance floor: r is clamped to max(r, eps) before inversion.\n\n"
        "Returns\n"
        "-------\n"
        "X : torch.Tensor, shape (nm, M), float32, CUDA\n"
        "    M = n_atoms*(n_atoms-1)//2.  Entry [m, p] = 1/r_{ij} for pair p=(i<j).",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "generate_with_gradients",
        kf::cuda::bindings::entry(&kf::cuda::invdist::inverse_distance_upper_and_jacobian_cuda),
        py::arg("R"),
        py::arg("n_atoms"),
        py::kw_only(),
        py::arg("eps") = 1e-12f,
        "Compute batched inverse-distance representation and Jacobian on GPU.\n\n"
        "Parameters\n"
        "----------\n"
        "coords : torch.Tensor, shape (nm, n_atoms, 3), float32, CUDA\n"
        "n_atoms : int\n"
        "eps : float, default 1e-6\n\n"
        "Returns\n"
        "-------\n"
        "(X, dX) : tuple of torch.Tensor\n"
        "    X  : (nm, M),    float32, CUDA\n"
        "    dX : (nm, D, M), float32, CUDA    D = 3*n_atoms\n"
        "    dX[m, 3*a+d, p] = d(1/r_ij)/d(R_{a,d}) for pair p=(i<j), atom a, dim d.",
        py::call_guard<py::gil_scoped_release>()
    );
}
