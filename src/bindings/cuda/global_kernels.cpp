// cuda_global_kernels_bindings.cpp — PyTorch-extension bindings for
// kf::cuda::global::kernel_full_symm and
// kf::cuda::global::kernel_full_matvec.
//
// Exposed Python functions (module: cuda_global_kernels):
//
//   kernel_full_symm(X, dX, sigma)
//       X   : (N, M)    float32 CUDA tensor
//       dX  : (N, D, M) float32 CUDA tensor
//       sigma: float
//       → K_full : (N*(1+D), N*(1+D)) float32 CUDA tensor, fully symmetric
//
//   kernel_full_matvec(X1, dX1, X2, alpha_E, alpha_desc, sigma)
//       X1          : (n1, M)    float32 CUDA
//       dX1         : (n1, D, M) float32 CUDA
//       X2          : (n2, M)    float32 CUDA
//       alpha_E      : (n2,)      float32 CUDA
//       alpha_desc : (n2, M)    float32 CUDA  [= Σ_d J_t[m,d,:] * alpha_F[m,d]]
//       sigma        : float
//       → (E_pred : (n1,) float32 CUDA,
//          dY_pred : (n1*D,) float32 CUDA)

#include "cuda/kernels/global_kernels.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <string>

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Validation helper
// ---------------------------------------------------------------------------

static void check_cuda_float32(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

// ---------------------------------------------------------------------------
// kernel_full_symm
// ---------------------------------------------------------------------------

torch::Tensor py_kernel_full_symm(
    torch::Tensor X,   // (N, M)
    torch::Tensor dX,  // (N, D, M)
    double sigma
) {
    check_cuda_float32(X, "X");
    check_cuda_float32(dX, "dX");
    TORCH_CHECK_VALUE(X.dim() == 2, "X must be 2-D (N, M)");
    TORCH_CHECK_VALUE(dX.dim() == 3, "dX must be 3-D (N, D, M)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int N = (int)X.size(0);
    int M = (int)X.size(1);
    int D = (int)dX.size(1);
    TORCH_CHECK_VALUE(dX.size(0) == N, "dX.size(0) must equal N");
    TORCH_CHECK_VALUE(dX.size(2) == M, "dX.size(2) must equal M");

    long long full = (long long)N * (1 + D);

    // Allocate output (square, float32, CUDA).
    // Since K_full is symmetric, the col-major byte layout
    // stored by cuBLAS equals the row-major layout PyTorch uses.
    auto K_full = torch::empty({full, full}, X.options());

    // Reshape dX: (N, D, M) → (N*D, M), same contiguous storage.
    auto dXT = dX.reshape({(long long)N * D, M});

    kf::cuda::global::kernel_full_symm(
        X.data_ptr<float>(),
        dXT.data_ptr<float>(),
        K_full.data_ptr<float>(),
        (float)sigma,
        N,
        M,
        D
    );

    return K_full;
}

// ---------------------------------------------------------------------------
// kernel_full_matvec
// ---------------------------------------------------------------------------

std::pair<torch::Tensor, torch::Tensor> py_kernel_full_matvec(
    torch::Tensor X1,          // (n1, M)
    torch::Tensor dX1,         // (n1, D, M)
    torch::Tensor X2,          // (n2, M)
    torch::Tensor alpha_E,     // (n2,)
    torch::Tensor alpha_desc,  // (n2, M)
    double sigma
) {
    check_cuda_float32(X1, "X1");
    check_cuda_float32(dX1, "dX1");
    check_cuda_float32(X2, "X2");
    check_cuda_float32(alpha_E, "alpha_E");
    check_cuda_float32(alpha_desc, "alpha_desc");

    TORCH_CHECK_VALUE(X1.dim() == 2, "X1 must be 2-D (n1, M)");
    TORCH_CHECK_VALUE(dX1.dim() == 3, "dX1 must be 3-D (n1, D, M)");
    TORCH_CHECK_VALUE(X2.dim() == 2, "X2 must be 2-D (n2, M)");
    TORCH_CHECK_VALUE(alpha_E.dim() == 1, "alpha_E must be 1-D (n2,)");
    TORCH_CHECK_VALUE(alpha_desc.dim() == 2, "alpha_desc must be 2-D (n2, M)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int n1 = (int)X1.size(0);
    int M = (int)X1.size(1);
    int D = (int)dX1.size(1);
    int n2 = (int)X2.size(0);

    TORCH_CHECK_VALUE(dX1.size(0) == n1, "dX1.size(0) must equal n1");
    TORCH_CHECK_VALUE(dX1.size(2) == M, "dX1.size(2) must equal M");
    TORCH_CHECK_VALUE(X2.size(1) == M, "X2.size(1) must equal M");
    TORCH_CHECK_VALUE(alpha_E.size(0) == n2, "alpha_E.size(0) must equal n2");
    TORCH_CHECK_VALUE(alpha_desc.size(0) == n2, "alpha_desc.size(0) must equal n2");
    TORCH_CHECK_VALUE(alpha_desc.size(1) == M, "alpha_desc.size(1) must equal M");

    // Allocate outputs
    auto opts = X1.options();
    auto E_pred = torch::empty({n1}, opts);
    auto F_pred = torch::empty({n1 * D}, opts);  // flat (n1*D,), like kernel_full rows

    // Reshape dX1: (n1, D, M) → (n1*D, M)
    auto dXT_q = dX1.reshape({(long long)n1 * D, M});

    kf::cuda::global::kernel_full_matvec(
        X1.data_ptr<float>(),
        dXT_q.data_ptr<float>(),
        X2.data_ptr<float>(),
        alpha_E.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        E_pred.data_ptr<float>(),
        F_pred.data_ptr<float>(),
        (float)sigma,
        n1,
        n2,
        M,
        D
    );

    return {E_pred, F_pred};
}

// ---------------------------------------------------------------------------
// kernel_full_symm_rfp
// ---------------------------------------------------------------------------

torch::Tensor py_kernel_full_symm_rfp(
    torch::Tensor X,   // (N, M)
    torch::Tensor dX,  // (N, D, M)
    double sigma
) {
    check_cuda_float32(X, "X");
    check_cuda_float32(dX, "dX");
    TORCH_CHECK_VALUE(X.dim() == 2, "X must be 2-D (N, M)");
    TORCH_CHECK_VALUE(dX.dim() == 3, "dX must be 3-D (N, D, M)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int N = (int)X.size(0);
    int M = (int)X.size(1);
    int D = (int)dX.size(1);
    TORCH_CHECK_VALUE(dX.size(0) == N, "dX.size(0) must equal N");
    TORCH_CHECK_VALUE(dX.size(2) == M, "dX.size(2) must equal M");

    long long BIG = (long long)N * (1 + D);
    long long nt = BIG * (BIG + 1) / 2;

    auto K_rfp = torch::empty({nt}, X.options());

    // Reshape dX: (N, D, M) → (N*D, M), same contiguous storage.
    auto dXT = dX.reshape({(long long)N * D, M});

    kf::cuda::global::kernel_full_symm_rfp(
        X.data_ptr<float>(),
        dXT.data_ptr<float>(),
        K_rfp.data_ptr<float>(),
        (float)sigma,
        N,
        M,
        D
    );

    return K_rfp;
}

// ---------------------------------------------------------------------------
// kernel_symm_rfp
// ---------------------------------------------------------------------------

torch::Tensor py_kernel_symm_rfp(
    torch::Tensor X,  // (N, M)
    double sigma
) {
    check_cuda_float32(X, "X");
    TORCH_CHECK_VALUE(X.dim() == 2, "X must be 2-D (N, M)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int N = (int)X.size(0);
    int M = (int)X.size(1);

    long long nt = (long long)N * (N + 1) / 2;
    auto K_rfp = torch::empty({nt}, X.options());

    kf::cuda::global::kernel_symm_rfp(
        X.data_ptr<float>(),
        K_rfp.data_ptr<float>(),
        (float)sigma,
        N,
        M
    );

    return K_rfp;
}

// ---------------------------------------------------------------------------
// py_rfp_potrf
// ---------------------------------------------------------------------------

static bool parse_uplo_upper(const std::string &uplo) {
    if (uplo == "L" || uplo == "l") return false;
    if (uplo == "U" || uplo == "u") return true;
    TORCH_CHECK_VALUE(false, "uplo must be 'L' or 'U', got '", uplo, "'");
    return false;
}

static void check_cuda_float(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(
        t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat64,
        name,
        " must be float32 or float64"
    );
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

int py_rfp_potrf(torch::Tensor K_rfp, int N, double l2, const std::string &uplo) {
    check_cuda_float(K_rfp, "K_rfp");
    TORCH_CHECK_VALUE(K_rfp.dim() == 1, "K_rfp must be 1-D");
    TORCH_CHECK_VALUE(
        K_rfp.size(0) == (long long)N * (N + 1) / 2,
        "K_rfp.size(0) must equal N*(N+1)/2"
    );

    const bool uplo_upper = parse_uplo_upper(uplo);
    int info = 0;
    if (K_rfp.scalar_type() == torch::kFloat64) {
        kf::cuda::global::rfp_potrf(K_rfp.data_ptr<double>(), N, l2, &info, uplo_upper);
    } else {
        kf::cuda::global::rfp_potrf(K_rfp.data_ptr<float>(), N, (float)l2, &info, uplo_upper);
    }
    return info;
}

// ---------------------------------------------------------------------------
// py_rfp_potrs
// ---------------------------------------------------------------------------

void py_rfp_potrs(torch::Tensor L_rfp, torch::Tensor B, const std::string &uplo) {
    check_cuda_float(L_rfp, "L_rfp");
    check_cuda_float(B, "B");
    TORCH_CHECK_VALUE(
        L_rfp.scalar_type() == B.scalar_type(),
        "L_rfp and B must have the same dtype"
    );
    TORCH_CHECK_VALUE(L_rfp.dim() == 1, "L_rfp must be 1-D");
    TORCH_CHECK_VALUE(B.dim() == 2, "B must be 2-D (N, nrhs)");
    TORCH_CHECK_VALUE(B.is_contiguous(), "B must be contiguous");

    int N = (int)B.size(0);
    int nrhs = (int)B.size(1);
    TORCH_CHECK_VALUE(
        L_rfp.size(0) == (long long)N * (N + 1) / 2,
        "L_rfp.size(0) must equal N*(N+1)/2"
    );

    const bool uplo_upper = parse_uplo_upper(uplo);
    // curfp*pftrs expects column-major (N, nrhs) with LDA=N. A contiguous Torch
    // (N, nrhs) tensor is row-major; for nrhs==1 the layouts coincide, but for
    // nrhs>1 we must solve in a transposed contiguous workspace and copy back.
    if (nrhs == 1) {
        if (L_rfp.scalar_type() == torch::kFloat64) {
            kf::cuda::global::rfp_potrs(
                L_rfp.data_ptr<double>(),
                B.data_ptr<double>(),
                N,
                nrhs,
                uplo_upper
            );
        } else {
            kf::cuda::global::rfp_potrs(
                L_rfp.data_ptr<float>(),
                B.data_ptr<float>(),
                N,
                nrhs,
                uplo_upper
            );
        }
        return;
    }

    auto B_cm = B.transpose(0, 1).contiguous();  // (nrhs, N) row-major ≡ (N, nrhs) col-major
    // contiguous() packs on the current Torch stream; cuRFP uses its handle stream
    // (default). Synchronize so the solve cannot read B_cm before packing finishes.
    c10::cuda::getCurrentCUDAStream().synchronize();
    if (L_rfp.scalar_type() == torch::kFloat64) {
        kf::cuda::global::rfp_potrs(
            L_rfp.data_ptr<double>(),
            B_cm.data_ptr<double>(),
            N,
            nrhs,
            uplo_upper
        );
    } else {
        kf::cuda::global::rfp_potrs(
            L_rfp.data_ptr<float>(),
            B_cm.data_ptr<float>(),
            N,
            nrhs,
            uplo_upper
        );
    }
    B.copy_(B_cm.transpose(0, 1));
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

PYBIND11_MODULE(cuda_global_kernels, m) {
    m.doc() = "CUDA Gaussian kernels for global descriptors (private; use "
              "kernelforge.cuda.kernels.global_).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "kernel_full_symm",
        kf::cuda::bindings::entry(&py_kernel_full_symm),
        py::arg("X"),
        py::arg("dX"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric energy + force kernel (global descriptors).

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, M)
dX : torch.Tensor, shape (n, D, M)
sigma : float

Returns
-------
K : torch.Tensor, shape (n (1 + D), n (1 + D))
)pbdoc"
    );

    m.def(
        "kernel_full_symm_rfp",
        kf::cuda::bindings::entry(&py_kernel_full_symm_rfp),
        py::arg("X"),
        py::arg("dX"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric energy + force kernel in RFP storage (TRANSR='N', UPLO='U').

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, M)
dX : torch.Tensor, shape (n, D, M)
sigma : float

Returns
-------
K_rfp : torch.Tensor
)pbdoc"
    );

    m.def(
        "kernel_full_matvec",
        kf::cuda::bindings::entry(&py_kernel_full_matvec),
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("X2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Energies and forces from the combined kernel without forming it.

All tensors on one CUDA device (float32).

Parameters
----------
X1 : torch.Tensor, shape (n1, M)
dX1 : torch.Tensor, shape (n1, D, M)
X2 : torch.Tensor, shape (n2, M)
alpha_E : torch.Tensor, shape (n2,)
alpha_desc : torch.Tensor, shape (n2, M)
sigma : float

Returns
-------
E : torch.Tensor, shape (n1,)
dY : torch.Tensor, shape (n1 D,)
    The derivative rows of ``kernel_full`` applied to the coefficients (+d/dR1, flat,
    kernel_full row order). See *Signs* in docs/conventions.md for the forces.
)pbdoc"
    );

    m.def(
        "kernel_symm_rfp",
        kf::cuda::bindings::entry(&py_kernel_symm_rfp),
        py::arg("X"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric Gaussian kernel in RFP storage (TRANSR='N', UPLO='U').

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, M)
sigma : float

Returns
-------
K_rfp : torch.Tensor, shape (n (n + 1) / 2,)
)pbdoc"
    );

    m.def(
        "rfp_potrf",
        kf::cuda::bindings::entry(&py_rfp_potrf),
        py::arg("K_rfp"),
        py::arg("n"),
        py::kw_only(),
        py::arg("l2") = 0.0,
        py::arg("uplo") = "U",
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
In-place Cholesky factorisation of ``K + l2 I`` in RFP storage.

All tensors on one CUDA device (float32 or float64).

Parameters
----------
K_rfp : torch.Tensor, shape (n (n + 1) / 2,), float32 or float64
    Overwritten by the factor.
n : int
l2 : float
uplo : {'U', 'L'}, default 'U'
    LAPACK flag; 'U' is the layout of every KernelForge RFP kernel.

Returns
-------
info : int
    0 on success, > 0 if not positive definite.
)pbdoc"
    );

    m.def(
        "rfp_potrs",
        kf::cuda::bindings::entry(&py_rfp_potrs),
        py::arg("L_rfp"),
        py::arg("B"),
        py::kw_only(),
        py::arg("uplo") = "U",
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Solve with a factor from ``py_rfp_potrf``; ``B`` is overwritten by the solution.

All tensors on one CUDA device (float32 or float64).

Parameters
----------
L_rfp : torch.Tensor
B : torch.Tensor, shape (n, nrhs)
uplo : {'U', 'L'}, default 'U'

Returns
-------
None
)pbdoc"
    );
}
