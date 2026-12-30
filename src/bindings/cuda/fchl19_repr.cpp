// cuda_fchl19_repr_bindings.cpp — PyTorch-extension bindings for the GPU FCHL19
// forward representation and coordinate Jacobians (FP32 and FP64).
//
// The three_body_weight parameter is normalised internally (identical to the
// CPU fchl19_repr module convention):
//   norm = sqrt(eta3 / pi) * three_body_weight

#include "cuda/representations/fchl19_repr.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <cmath>

#include <torch/extension.h>

namespace py = pybind11;

static torch::Tensor py_generate(
    torch::Tensor coords,  // (nm, max_atoms, 3) float32 or float64 CUDA
    torch::Tensor Q,       // (nm, max_atoms)    int32 CUDA
    torch::Tensor N,       // (nm,)              int32 CUDA
    int nelements, int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta,
    double rcut, double acut, double two_body_decay, double three_body_decay,
    double three_body_weight, bool deterministic
) {
    const double w3_norm = std::sqrt(eta3 / M_PI) * three_body_weight;
    return kf::cuda::fchl19::generate(
        coords,
        Q,
        N,
        nelements,
        nRs2,
        nRs3,
        nFourier,
        eta2,
        eta3,
        zeta,
        rcut,
        acut,
        two_body_decay,
        three_body_decay,
        w3_norm,
        deterministic
    );
}

static std::tuple<torch::Tensor, torch::Tensor> py_generate_with_gradients(
    torch::Tensor coords, torch::Tensor Q, torch::Tensor N, int nelements, int nRs2, int nRs3,
    int nFourier, double eta2, double eta3, double zeta, double rcut, double acut,
    double two_body_decay, double three_body_decay, double three_body_weight, bool deterministic
) {
    const double w3_norm = std::sqrt(eta3 / M_PI) * three_body_weight;
    return kf::cuda::fchl19::generate_with_gradients(
        coords,
        Q,
        N,
        nelements,
        nRs2,
        nRs3,
        nFourier,
        eta2,
        eta3,
        zeta,
        rcut,
        acut,
        two_body_decay,
        three_body_decay,
        w3_norm,
        deterministic
    );
}

static std::tuple<torch::Tensor, torch::Tensor> py_generate_with_gradients_md_single(
    torch::Tensor coords, torch::Tensor Q, torch::Tensor N, int nelements, int nRs2, int nRs3,
    int nFourier, double eta2, double eta3, double zeta, double rcut, double acut,
    double two_body_decay, double three_body_decay, double three_body_weight, bool deterministic
) {
    const double w3_norm = std::sqrt(eta3 / M_PI) * three_body_weight;
    return kf::cuda::fchl19::generate_with_gradients_md_single(
        coords,
        Q,
        N,
        nelements,
        nRs2,
        nRs3,
        nFourier,
        eta2,
        eta3,
        zeta,
        rcut,
        acut,
        two_body_decay,
        three_body_decay,
        w3_norm,
        deterministic
    );
}

PYBIND11_MODULE(cuda_fchl19_repr, m) {
    m.doc() = "CUDA FCHL19 descriptors (private; use kernelforge.cuda.representations.fchl19).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "generate",
        kf::cuda::bindings::entry(&py_generate),
        py::arg("R"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("n_elements"),
        py::kw_only(),
        py::arg("nRs2") = 24,
        py::arg("nRs3") = 20,
        py::arg("nFourier") = 1,
        py::arg("eta2") = 0.32,
        py::arg("eta3") = 2.7,
        py::arg("zeta") = M_PI,
        py::arg("rcut") = 8.0,
        py::arg("acut") = 8.0,
        py::arg("two_body_decay") = 1.8,
        py::arg("three_body_decay") = 0.57,
        py::arg("three_body_weight") = 13.4,
        py::arg("deterministic") = false,
        R"doc(
Generate FCHL19 ACSF representations on the GPU (float32 or float64).

Parameters
----------
R : torch.Tensor, shape (nm, max_atoms, 3), float32 or float64, CUDA
    Batched padded Cartesian coordinates.
element_idx : torch.Tensor, shape (nm, max_atoms), int32, CUDA
    Element indices in [0, n_elements).  Padded slots may hold any value.
N : torch.Tensor, shape (nm,), int32, CUDA
    Number of active atoms per molecule.
n_elements : int
    Number of distinct element types.
nRs2 : int, default 24
    Number of two-body radial basis functions.
nRs3 : int, default 20
    Number of three-body radial basis functions.
nFourier : int, default 1
    Number of Fourier (angular) harmonics.  nabasis = 2*nFourier.
eta2 : float, default 0.32
    Two-body lognormal Gaussian width parameter.
eta3 : float, default 2.7
    Three-body Gaussian width parameter.
zeta : float, default pi
    Angular decay parameter.
rcut : float, default 8.0
    Two-body cutoff radius (Angstrom).
acut : float, default 8.0
    Three-body cutoff radius (Angstrom).
two_body_decay : float, default 1.8
    Power-law decay exponent for two-body prefactor.
three_body_decay : float, default 0.57
    Power-law decay exponent for three-body ATM denominator.
three_body_weight : float, default 13.4
    Three-body weight; rescaled internally by sqrt(eta3/pi).
deterministic : bool, default False
    Use sequential single-thread accumulation per atom for bit-for-bit determinism.

Returns
-------
rep : torch.Tensor, shape (nm, max_atoms, rep_size), matching ``R.dtype``, CUDA
    Per-atom FCHL19 representations.  Padded slots (i >= N[m]) are zeroed.
    rep_size = n_elements*nRs2 + n_elements*(n_elements+1)//2 * nRs3 * 2*nFourier
)doc",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "generate_with_gradients",
        kf::cuda::bindings::entry(&py_generate_with_gradients),
        py::arg("R"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("n_elements"),
        py::kw_only(),
        py::arg("nRs2") = 24,
        py::arg("nRs3") = 20,
        py::arg("nFourier") = 1,
        py::arg("eta2") = 0.32,
        py::arg("eta3") = 2.7,
        py::arg("zeta") = M_PI,
        py::arg("rcut") = 8.0,
        py::arg("acut") = 8.0,
        py::arg("two_body_decay") = 1.8,
        py::arg("three_body_decay") = 0.57,
        py::arg("three_body_weight") = 13.4,
        py::arg("deterministic") = false,
        R"doc(
Generate FCHL19 ACSF representations and coordinate Jacobians on the GPU (float32 or float64).

Returns
-------
(rep, grad)
    rep : torch.Tensor, shape (nm, max_atoms, rep_size), matching ``R.dtype``, CUDA
    grad : torch.Tensor, shape (nm, max_atoms, rep_size, max_atoms, 3), matching ``R.dtype``, CUDA
)doc",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_generate_with_gradients_md_single",
        kf::cuda::bindings::entry(&py_generate_with_gradients_md_single),
        py::arg("R"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("n_elements"),
        py::kw_only(),
        py::arg("nRs2") = 24,
        py::arg("nRs3") = 20,
        py::arg("nFourier") = 1,
        py::arg("eta2") = 0.32,
        py::arg("eta3") = 2.7,
        py::arg("zeta") = M_PI,
        py::arg("rcut") = 8.0,
        py::arg("acut") = 8.0,
        py::arg("two_body_decay") = 1.8,
        py::arg("three_body_decay") = 0.57,
        py::arg("three_body_weight") = 13.4,
        py::arg("deterministic") = false,
        R"doc(
Generate FCHL19 ACSF representations and Jacobians on the GPU (float32 or float64) using an
MD-oriented single-molecule gradient path.

This specialized path is intended for ``nm == 1`` inference workloads.

Returns
-------
(rep, grad)
    rep : torch.Tensor, shape (1, max_atoms, rep_size), matching ``R.dtype``, CUDA
    grad : torch.Tensor, shape (1, max_atoms, rep_size, max_atoms, 3), matching ``R.dtype``, CUDA
)doc",
        py::call_guard<py::gil_scoped_release>()
    );
}
