// cuda_solvers_bindings.cpp — pybind11 bindings for cuda_solvers

#include "cuda/linalg/solvers.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

PYBIND11_MODULE(cuda_solvers, m) {
    m.doc() = "CUDA least-squares solvers via cuSOLVER/cuBLAS (FP32).";

    m.def(
        "cuda_solve_svd",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_svd),
        py::arg("Z"),
        py::arg("y"),
        py::arg("rcond") = 0.0,
        py::arg("z_col_major") = false,
        "Solve min_w ||Z @ w - y||_2 via truncated SVD (GPU, FP32).\n"
        "Z is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor.\n"
        "If z_col_major=True, Z is (n, m) col-major (avoids internal transpose).\n"
        "rcond: singular values < rcond * S_max are treated as zero.\n"
        "rcond <= 0 uses machine-epsilon heuristic (numpy default).\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "cuda_solve_svdr",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_svdr),
        py::arg("Z"),
        py::arg("y"),
        py::arg("rcond") = 0.0,
        py::arg("k"),
        py::arg("p") = 10,
        py::arg("niters") = 2,
        py::arg("z_col_major") = false,
        "Solve min_w ||Z @ w - y||_2 via randomized truncated SVD (GPU, FP32).\n"
        "Z is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.\n"
        "If z_col_major=True, Z is (n, m) col-major (avoids internal transpose).\n"
        "k: target rank (1 <= k <= n); only the top-k singular triplets are computed.\n"
        "p: oversampling parameter (k+p <= n); default 10.\n"
        "niters: power iterations for accuracy; default 2.\n"
        "rcond: singular values < rcond * S_max are treated as zero.\n"
        "rcond <= 0 uses machine-epsilon heuristic.\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "cuda_solve_qr",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_qr),
        py::arg("Z"),
        py::arg("y"),
        py::arg("z_col_major") = false,
        "Solve min_w ||Z @ w - y||_2 via QR (GPU, FP32).\n"
        "Z is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.\n"
        "If z_col_major=True, Z is (n, m) col-major (avoids internal transpose).\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "cuda_solve_gels",
        kf::cuda::bindings::entry(&kf::cuda::linalg::cuda_solve_gels),
        py::arg("Z"),
        py::arg("y"),
        py::arg("z_col_major") = false,
        py::arg("variant") = "SS",
        "Solve min_w ||Z @ w - y||_2 via cusolverDn<variant>gels IRS (GPU, FP32 output).\n"
        "Z is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.\n"
        "If z_col_major=True, Z is (n, m) col-major (avoids internal transpose).\n"
        "variant selects the internal precision used by the IRS solver:\n"
        "  'SS' — single/single (default)\n"
        "  'SH' — single/half\n"
        "  'SB' — single/bfloat16\n"
        "  'SX' — single/tensorfloat32\n"
        "All variants produce float32 output.\n"
        "No rcond truncation — use cuda_solve_svd for rank-deficient systems.\n"
        "Returns w: (n,) float32 CPU tensor.",
        py::call_guard<py::gil_scoped_release>()
    );
}
