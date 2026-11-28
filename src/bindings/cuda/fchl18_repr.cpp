#include "cuda/representations/fchl18_repr.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(cuda_fchl18_repr, m) {
    m.doc() = "CUDA FCHL18 representations (private; use kernelforge.cuda.representations.fchl18).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "generate",
        kf::cuda::bindings::entry(&kf::cuda::fchl18::generate_fchl18_cuda),
        py::arg("R"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("cut_distance") = 5.0,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
FCHL18 representations for a padded batch.

All tensors on one CUDA device (float32 or float64).

Parameters
----------
R : torch.Tensor, shape (n, max_size, 3)
Z : torch.Tensor, shape (n, max_size), int32
N : torch.Tensor, shape (n,), int32
cut_distance : float, default 5.0

Returns
-------
X : torch.Tensor, shape (n, max_size, 5, max_size)
NN : torch.Tensor, shape (n, max_size), int32
)pbdoc"
    );
}
