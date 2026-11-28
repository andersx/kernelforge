// cuda_solvers_bindings.cpp — pybind11 bindings for cuda_solvers

#include "cuda/linalg/solvers.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(cuda_linalg, m) {
    m.doc() = "CUDA least-squares solvers (private; use kernelforge.cuda.linalg).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "solve_svd",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_svd),
        py::arg("A"),
        py::arg("y"),
        py::kw_only(),
        py::arg("rcond") = 0.0,
        py::arg("col_major") = false,
        "Solve min_w ||A @ w - y||_2 via truncated SVD (GPU, FP32).\n"
        "A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor.\n"
        "If col_major=True, A is (n, m) col-major (avoids internal transpose).\n"
        "rcond: singular values < rcond * S_max are treated as zero.\n"
        "rcond <= 0 uses machine-epsilon heuristic (numpy default).\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "solve_svdr",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_svdr),
        py::arg("A"),
        py::arg("y"),
        py::kw_only(),
        py::arg("rcond") = 0.0,
        py::arg("k"),
        py::arg("p") = 10,
        py::arg("niters") = 2,
        py::arg("col_major") = false,
        "Solve min_w ||A @ w - y||_2 via randomized truncated SVD (GPU, FP32).\n"
        "A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.\n"
        "If col_major=True, A is (n, m) col-major (avoids internal transpose).\n"
        "k: target rank (1 <= k <= n); only the top-k singular triplets are computed.\n"
        "p: oversampling parameter (k+p <= n); default 10.\n"
        "niters: power iterations for accuracy; default 2.\n"
        "rcond: singular values < rcond * S_max are treated as zero.\n"
        "rcond <= 0 uses machine-epsilon heuristic.\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "solve_qr",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_qr),
        py::arg("A"),
        py::arg("y"),
        py::kw_only(),
        py::arg("col_major") = false,
        "Solve min_w ||A @ w - y||_2 via QR (GPU, FP32).\n"
        "A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.\n"
        "If col_major=True, A is (n, m) col-major (avoids internal transpose).\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "solve_gels",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_gels),
        py::arg("A"),
        py::arg("y"),
        py::kw_only(),
        py::arg("col_major") = false,
        py::arg("variant") = "SS",
        "Solve min_w ||A @ w - y||_2 via cusolverDn<variant>gels IRS (GPU, FP32 output).\n"
        "A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.\n"
        "If col_major=True, A is (n, m) col-major (avoids internal transpose).\n"
        "variant selects the internal precision used by the IRS solver:\n"
        "  'SS' — single/single (default)\n"
        "  'SH' — single/half\n"
        "  'SB' — single/bfloat16\n"
        "  'SX' — single/tensorfloat32\n"
        "All variants produce float32 output.\n"
        "No rcond truncation — use solve_svd for rank-deficient systems.\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );
}
