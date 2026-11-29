// cuda_rff_features_bindings.cpp — PyTorch-extension bindings for CUDA RFF features

#include "cuda/rff/rff_features.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(cuda_rff, m) {
    m.doc() = "CUDA random Fourier features (private; use kernelforge.cuda.rff).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "features",
        kf::cuda::bindings::entry(&kf::cuda::rff::features),
        py::arg("X"),
        py::arg("W"),
        py::arg("b"),
        "Compute global RFF features Z = sqrt(2/D) * cos(X @ W + b) on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "gramian_rfp",
        kf::cuda::bindings::entry(&kf::cuda::rff::gramian_rfp),
        py::arg("X"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::kw_only(),
        py::arg("chunk_size") = 256,
        "Compute RFP-packed Z.T @ Z and Z.T @ Y for energy-only RFF training.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "full_gramian_rfp",
        kf::cuda::bindings::entry(&kf::cuda::rff::full_gramian_rfp),
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::arg("dY"),
        py::kw_only(),
        py::arg("energy_chunk") = 256,
        py::arg("gradient_chunk") = 64,
        "Compute RFP-packed full energy+force normal equations for global RFF training.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "predict_energy",
        kf::cuda::bindings::entry(&kf::cuda::rff::predict_energy),
        py::arg("X"),
        py::arg("W"),
        py::arg("b"),
        py::arg("weights"),
        py::kw_only(),
        py::arg("chunk_size") = 256,
        "Compute energy predictions Z @ weights in chunks on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "predict_force",
        kf::cuda::bindings::entry(&kf::cuda::rff::predict_force),
        py::arg("X"),
        py::arg("dX"),
        py::arg("W"),
        py::arg("b"),
        py::arg("weights"),
        py::kw_only(),
        py::arg("chunk_size") = 64,
        "Forces F = -d(phi . weights)/dR = -G^T weights of the RFF energy model, in chunks on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "features_elemental",
        kf::cuda::bindings::entry(&kf::cuda::rff::features_elemental),
        py::arg("X"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        "Compute local elemental RFF features on GPU. Returns (nmol, D) row-major.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_features_elemental_col_major",
        kf::cuda::bindings::entry(&kf::cuda::rff::features_elemental_col_major),
        py::arg("X"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        "Compute local elemental RFF features on GPU. Returns (D, nmol) col-major.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "gradient_elemental",
        kf::cuda::bindings::entry(&kf::cuda::rff::gradient_elemental),
        py::arg("X"),
        py::arg("dX"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::kw_only(),
        py::arg("chunk_size") = 64,
        "Compute local elemental RFF gradient feature matrix G (total_naq, D) on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_gradient_elemental_col_major",
        kf::cuda::bindings::entry(&kf::cuda::rff::gradient_elemental_col_major),
        py::arg("X"),
        py::arg("dX"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::kw_only(),
        py::arg("chunk_size") = 64,
        "Compute local elemental RFF gradient feature matrix G (D, total_naq) col-major on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "gramian_elemental_rfp",
        kf::cuda::bindings::entry(&kf::cuda::rff::gramian_elemental_rfp),
        py::arg("X"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::kw_only(),
        py::arg("chunk_size") = 256,
        "Compute RFP-packed local elemental RFF energy-only normal equations.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "predict_energy_elemental",
        kf::cuda::bindings::entry(&kf::cuda::rff::predict_energy_elemental),
        py::arg("X"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::arg("weights"),
        py::kw_only(),
        py::arg("chunk_size") = 256,
        "Compute local elemental RFF energy predictions on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "full_gramian_elemental_rfp",
        kf::cuda::bindings::entry(&kf::cuda::rff::full_gramian_elemental_rfp),
        py::arg("X"),
        py::arg("dX"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::arg("Y"),
        py::arg("dY"),
        py::kw_only(),
        py::arg("energy_chunk") = 256,
        py::arg("gradient_chunk") = 64,
        "Compute RFP-packed local elemental RFF energy+force normal equations.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "predict_force_elemental",
        kf::cuda::bindings::entry(&kf::cuda::rff::predict_force_elemental),
        py::arg("X"),
        py::arg("dX"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::arg("weights"),
        py::kw_only(),
        py::arg("chunk_size") = 64,
        "Forces F = -d(phi . weights)/dR of the elemental RFF energy model, on GPU.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_predict_force_elemental_cached_topology",
        kf::cuda::bindings::entry(&kf::cuda::rff::predict_force_elemental_cached_topology),
        py::arg("X"),
        py::arg("dX"),
        py::arg("element_idx"),
        py::arg("N"),
        py::arg("W"),
        py::arg("b"),
        py::arg("weights"),
        py::arg("offsets"),
        py::arg("atom_maps"),
        py::arg("row_meta"),
        py::arg("total_rows_host"),
        py::arg("total_grads"),
        py::kw_only(),
        py::arg("chunk_size") = 64,
        "Compute local elemental RFF force predictions on GPU with cached topology.",
        py::call_guard<py::gil_scoped_release>()
    );
}
