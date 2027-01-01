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
//       → (E : (n1,) float32 CUDA,
//          dY : (n1*D,) float32 CUDA)

#include "cuda/kernels/global_kernels.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <variant>

#include <pybind11/stl.h>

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
    auto E = torch::empty({n1}, opts);
    auto dY = torch::empty({n1 * D}, opts);  // flat (n1*D,), like kernel_full rows

    // Reshape dX1: (n1, D, M) → (n1*D, M)
    auto dXT_q = dX1.reshape({(long long)n1 * D, M});

    kf::cuda::global::kernel_full_matvec(
        X1.data_ptr<float>(),
        dXT_q.data_ptr<float>(),
        X2.data_ptr<float>(),
        alpha_E.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        E.data_ptr<float>(),
        dY.data_ptr<float>(),
        (float)sigma,
        n1,
        n2,
        M,
        D
    );

    return {E, dY};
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

static void check_cuda_float64(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(t.scalar_type() == torch::kFloat64, name, " must be float64");
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

enum class OzakiMode { Auto, ForceOn, ForceOff };

static OzakiMode parse_ozaki_mode(const std::variant<bool, std::string> &ozaki) {
    if (const auto *b = std::get_if<bool>(&ozaki)) {
        return *b ? OzakiMode::ForceOn : OzakiMode::ForceOff;
    }
    const auto &s = std::get<std::string>(ozaki);
    if (s == "auto") return OzakiMode::Auto;
    TORCH_CHECK_VALUE(false, "ozaki must be 'auto', True, or False, got '", s, "'");
    return OzakiMode::Auto;
}

static int parse_mantissa_bits(const std::optional<int> &mantissa_bits) {
    if (!mantissa_bits.has_value()) return -1;
    TORCH_CHECK_VALUE(
        *mantissa_bits >= 0,
        "mantissa_bits must be None or >= 0, got ",
        *mantissa_bits
    );
    return *mantissa_bits;
}

static size_t parse_nonneg_bytes(int64_t v, const char *name) {
    TORCH_CHECK_VALUE(v >= 0, name, " must be >= 0, got ", v);
    return static_cast<size_t>(v);
}

static constexpr int kOzAutoPotrfMinN = 1024;
static constexpr int kOzAutoPotrsMinRhs = 64;

int py_rfp_potrf(
    torch::Tensor K_rfp, int N, double l2, const std::string &uplo,
    const std::variant<bool, std::string> &ozaki, std::optional<int> mantissa_bits,
    int64_t workspace_bytes, int64_t mem_budget_bytes
) {
    check_cuda_float(K_rfp, "K_rfp");
    TORCH_CHECK_VALUE(K_rfp.dim() == 1, "K_rfp must be 1-D");
    TORCH_CHECK_VALUE(N >= 0, "n must be >= 0, got ", N);
    TORCH_CHECK_VALUE(
        K_rfp.size(0) == (long long)N * (N + 1) / 2,
        "K_rfp.size(0) must equal N*(N+1)/2"
    );

    const bool uplo_upper = parse_uplo_upper(uplo);
    const OzakiMode mode = parse_ozaki_mode(ozaki);
    const int bits = parse_mantissa_bits(mantissa_bits);
    const size_t ws_bytes = parse_nonneg_bytes(workspace_bytes, "workspace_bytes");
    const size_t budget_bytes = parse_nonneg_bytes(mem_budget_bytes, "mem_budget_bytes");

    int info = 0;
    if (K_rfp.scalar_type() == torch::kFloat64) {
        const bool use_oz =
            (mode == OzakiMode::ForceOn) ||
            (mode == OzakiMode::Auto && N >= kOzAutoPotrfMinN && kf::cuda::global::oz_available());
        if (use_oz) {
            kf::cuda::global::rfp_potrf_oz(
                K_rfp.data_ptr<double>(),
                N,
                l2,
                &info,
                uplo_upper,
                bits,
                ws_bytes,
                budget_bytes
            );
        } else {
            kf::cuda::global::rfp_potrf(K_rfp.data_ptr<double>(), N, l2, &info, uplo_upper);
        }
    } else {
        TORCH_CHECK_VALUE(
            mode != OzakiMode::ForceOn,
            "ozaki=True requires a float64 tensor (got float32)"
        );
        kf::cuda::global::rfp_potrf(K_rfp.data_ptr<float>(), N, (float)l2, &info, uplo_upper);
    }
    return info;
}

int py_rfp_potrf_oz(
    torch::Tensor K_rfp, int N, double l2, const std::string &uplo,
    std::optional<int> mantissa_bits, int64_t workspace_bytes, int64_t mem_budget_bytes
) {
    check_cuda_float64(K_rfp, "K_rfp");
    TORCH_CHECK_VALUE(K_rfp.dim() == 1, "K_rfp must be 1-D");
    TORCH_CHECK_VALUE(N >= 0, "n must be >= 0, got ", N);
    TORCH_CHECK_VALUE(
        K_rfp.size(0) == (long long)N * (N + 1) / 2,
        "K_rfp.size(0) must equal N*(N+1)/2"
    );

    const bool uplo_upper = parse_uplo_upper(uplo);
    const int bits = parse_mantissa_bits(mantissa_bits);
    const size_t ws_bytes = parse_nonneg_bytes(workspace_bytes, "workspace_bytes");
    const size_t budget_bytes = parse_nonneg_bytes(mem_budget_bytes, "mem_budget_bytes");

    int info = 0;
    kf::cuda::global::rfp_potrf_oz(
        K_rfp.data_ptr<double>(),
        N,
        l2,
        &info,
        uplo_upper,
        bits,
        ws_bytes,
        budget_bytes
    );
    return info;
}

// ---------------------------------------------------------------------------
// py_rfp_potrs / py_rfp_potrs_oz
// ---------------------------------------------------------------------------

void py_rfp_potrs(
    torch::Tensor L_rfp, torch::Tensor B, const std::string &uplo,
    const std::variant<bool, std::string> &ozaki, std::optional<int> min_rhs,
    std::optional<int> mantissa_bits, int64_t workspace_bytes, int64_t mem_budget_bytes
) {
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
    const OzakiMode mode = parse_ozaki_mode(ozaki);
    const int bits = parse_mantissa_bits(mantissa_bits);
    const size_t ws_bytes = parse_nonneg_bytes(workspace_bytes, "workspace_bytes");
    const size_t budget_bytes = parse_nonneg_bytes(mem_budget_bytes, "mem_budget_bytes");
    const int eff_min_rhs = min_rhs.has_value() ? *min_rhs : -1;
    if (min_rhs.has_value()) {
        TORCH_CHECK_VALUE(*min_rhs >= 0, "min_rhs must be None or >= 0, got ", *min_rhs);
    }

    const bool is_f64 = (L_rfp.scalar_type() == torch::kFloat64);
    if (!is_f64) {
        TORCH_CHECK_VALUE(
            mode != OzakiMode::ForceOn,
            "ozaki=True requires float64 tensors (got float32)"
        );
    }
    const int auto_thresh = (eff_min_rhs >= 0) ? eff_min_rhs : kOzAutoPotrsMinRhs;
    const bool use_oz =
        is_f64 &&
        ((mode == OzakiMode::ForceOn) ||
         (mode == OzakiMode::Auto && nrhs >= auto_thresh && kf::cuda::global::oz_available()));

    // curfp*pftrs expects column-major (N, nrhs) with LDA=N. A contiguous Torch
    // (N, nrhs) tensor is row-major; for nrhs==1 the layouts coincide, but for
    // nrhs>1 we must solve in a transposed contiguous workspace and copy back.
    if (nrhs == 1) {
        if (use_oz) {
            kf::cuda::global::rfp_potrs_oz(
                L_rfp.data_ptr<double>(),
                B.data_ptr<double>(),
                N,
                nrhs,
                uplo_upper,
                eff_min_rhs,
                bits,
                ws_bytes,
                budget_bytes
            );
        } else if (is_f64) {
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
    if (use_oz) {
        kf::cuda::global::rfp_potrs_oz(
            L_rfp.data_ptr<double>(),
            B_cm.data_ptr<double>(),
            N,
            nrhs,
            uplo_upper,
            eff_min_rhs,
            bits,
            ws_bytes,
            budget_bytes
        );
    } else if (is_f64) {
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

void py_rfp_potrs_oz(
    torch::Tensor L_rfp, torch::Tensor B, const std::string &uplo, std::optional<int> min_rhs,
    std::optional<int> mantissa_bits, int64_t workspace_bytes, int64_t mem_budget_bytes
) {
    check_cuda_float64(L_rfp, "L_rfp");
    check_cuda_float64(B, "B");
    py_rfp_potrs(L_rfp, B, uplo, true, min_rhs, mantissa_bits, workspace_bytes, mem_budget_bytes);
}

// ---------------------------------------------------------------------------
// Dense Ozaki-II routines (used by kernelforge.cuda._fp64)
// ---------------------------------------------------------------------------

static curfp_oz::Dense dense(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(
        t.is_cuda() && t.scalar_type() == torch::kFloat64 && t.dim() == 2 && t.numel() > 0,
        name,
        " must be a non-empty 2-D float64 CUDA tensor"
    );
    constexpr int64_t kMax = std::numeric_limits<int>::max();
    const int64_t m = t.size(0), n = t.size(1);
    TORCH_CHECK_VALUE(m <= kMax && n <= kMax, name, " is too large");
    double *p = t.data_ptr<double>();
    const int rows = static_cast<int>(m), cols = static_cast<int>(n);
    if ((n == 1 || t.stride(1) == 1) && (m == 1 || t.stride(0) >= n))
        return {p, static_cast<long>(m == 1 ? n : t.stride(0)), rows, cols, true};
    if ((m == 1 || t.stride(0) == 1) && (n == 1 || t.stride(1) >= m))
        return {p, static_cast<long>(n == 1 ? m : t.stride(1)), rows, cols, false};
    TORCH_CHECK_VALUE(false, "the rows or the columns of ", name, " must be contiguous");
    return {};
}

static void check_square(const curfp_oz::Dense &a, const char *name) {
    TORCH_CHECK_VALUE(a.m == a.n, name, " must be square, got (", a.m, ", ", a.n, ")");
}

static void check_bits(int mantissa_bits) {
    TORCH_CHECK_VALUE(mantissa_bits >= 0, "mantissa_bits must be >= 0, got ", mantissa_bits);
}

void py_oz_gemm(
    torch::Tensor C, torch::Tensor A, torch::Tensor B, double alpha, double beta, int mantissa_bits
) {
    const auto c = dense(C, "C"), a = dense(A, "A"), b = dense(B, "B");
    TORCH_CHECK_VALUE(
        c.m == a.m && c.n == b.m && a.n == b.n,
        "C (m, n), A (m, k) and B (n, k) do not match"
    );
    check_bits(mantissa_bits);
    kf::cuda::global::oz_gemm(c, a, b, alpha, beta, mantissa_bits);
}

void py_oz_syrk(torch::Tensor C, torch::Tensor A, double alpha, double beta, int mantissa_bits) {
    const auto c = dense(C, "C"), a = dense(A, "A");
    check_square(c, "C");
    TORCH_CHECK_VALUE(c.m == a.m, "C (n, n) and A (n, k) do not match");
    check_bits(mantissa_bits);
    kf::cuda::global::oz_syrk(c, a, alpha, beta, mantissa_bits);
}

void py_oz_trsm(torch::Tensor L, torch::Tensor X, bool trans, int mantissa_bits) {
    const auto l = dense(L, "L"), x = dense(X, "X");
    check_square(l, "L");
    TORCH_CHECK_VALUE(l.m == x.m, "L (n, n) and X (n, nrhs) do not match");
    check_bits(mantissa_bits);
    kf::cuda::global::oz_trsm(l, x, trans, mantissa_bits);
}

int py_oz_potrf(torch::Tensor A, int mantissa_bits) {
    const auto a = dense(A, "A");
    check_square(a, "A");
    check_bits(mantissa_bits);
    int info = 0;
    kf::cuda::global::oz_potrf(a, &info, mantissa_bits);
    return info;
}

std::tuple<int, int, int> py_cublas_version() {
    const int v = kf::cuda::global::cublas_version();
    return {v / 10000, (v / 100) % 100, v % 100};
}

bool py_oz_available() {
    return kf::cuda::global::oz_available();
}

void py_set_oz_mantissa_bits(int bits) {
    kf::cuda::global::set_oz_mantissa_bits(bits);
}

int py_get_oz_mantissa_bits() {
    return kf::cuda::global::get_oz_mantissa_bits();
}

void py_release_oz_cache() {
    kf::cuda::global::release_oz_cache();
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
        py::arg("ozaki") = std::variant<bool, std::string>(std::string("auto")),
        py::arg("mantissa_bits") = std::nullopt,
        py::arg("workspace_bytes") = int64_t{0},
        py::arg("mem_budget_bytes") = int64_t{0},
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
In-place Cholesky factorisation of ``K + l2 I`` in RFP storage.

All tensors on one CUDA device (float32 or float64).

For ``float64`` tensors, ``ozaki='auto'`` (default) uses cuRFP's Ozaki-II
FP64-emulated GEMM factorization when cuBLAS >= 13.7 (CUDA 13.4+) is loaded and
``n >= 1024``, falling back transparently to native FP64 otherwise.

Parameters
----------
K_rfp : torch.Tensor, shape (n (n + 1) / 2,), float32 or float64
    Overwritten by the factor.
n : int
l2 : float, default 0.0
uplo : {'U', 'L'}, default 'U'
    LAPACK flag; 'U' is the layout of every KernelForge RFP kernel.
ozaki : {'auto', True, False}, default 'auto'
    Select Ozaki-II FP64 emulation for float64 inputs.
mantissa_bits : int or None, default None
    Mantissa precision for Ozaki-II (None = handle default, 0 = automatic,
    > 0 = fixed bits such as 55).
workspace_bytes : int, default 0
    cuBLASLt emulation workspace size in bytes (0 = automatic).
mem_budget_bytes : int, default 0
    Target total extra GPU memory in bytes when ``workspace_bytes == 0``.

Returns
-------
info : int
    0 on success, > 0 if not positive definite.
)pbdoc"
    );

    m.def(
        "rfp_potrf_oz",
        kf::cuda::bindings::entry(&py_rfp_potrf_oz),
        py::arg("K_rfp"),
        py::arg("n"),
        py::kw_only(),
        py::arg("l2") = 0.0,
        py::arg("uplo") = "U",
        py::arg("mantissa_bits") = std::nullopt,
        py::arg("workspace_bytes") = int64_t{0},
        py::arg("mem_budget_bytes") = int64_t{0},
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
In-place FP64 Cholesky factorisation of ``K + l2 I`` in RFP storage using Ozaki-II.

Requires a float64 CUDA tensor and cuBLAS >= 13.7 (CUDA 13.4+) at run time.

Parameters
----------
K_rfp : torch.Tensor, shape (n (n + 1) / 2,), float64
    Overwritten by the factor.
n : int
l2 : float, default 0.0
uplo : {'U', 'L'}, default 'U'
mantissa_bits : int or None, default None
    None = handle default, 0 = automatic dynamic precision, > 0 = fixed bits.
workspace_bytes : int, default 0
mem_budget_bytes : int, default 0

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
        py::arg("ozaki") = std::variant<bool, std::string>(std::string("auto")),
        py::arg("min_rhs") = std::nullopt,
        py::arg("mantissa_bits") = std::nullopt,
        py::arg("workspace_bytes") = int64_t{0},
        py::arg("mem_budget_bytes") = int64_t{0},
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Solve with a factor from ``rfp_potrf``; ``B`` is overwritten by the solution.

All tensors on one CUDA device (float32 or float64).

Parameters
----------
L_rfp : torch.Tensor
B : torch.Tensor, shape (n, nrhs)
uplo : {'U', 'L'}, default 'U'
ozaki : {'auto', True, False}, default 'auto'
    Use Ozaki-II FP64 emulation for float64 inputs with many right-hand sides.
min_rhs : int or None, default None
    Minimum number of right-hand sides for Ozaki-II solve (None = automatic).
mantissa_bits : int or None, default None
workspace_bytes : int, default 0
mem_budget_bytes : int, default 0

Returns
-------
None
)pbdoc"
    );

    m.def(
        "rfp_potrs_oz",
        kf::cuda::bindings::entry(&py_rfp_potrs_oz),
        py::arg("L_rfp"),
        py::arg("B"),
        py::kw_only(),
        py::arg("uplo") = "U",
        py::arg("min_rhs") = std::nullopt,
        py::arg("mantissa_bits") = std::nullopt,
        py::arg("workspace_bytes") = int64_t{0},
        py::arg("mem_budget_bytes") = int64_t{0},
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Solve with a float64 RFP Cholesky factor using Ozaki-II emulated GEMMs.

``B`` is overwritten by the solution. Below ``min_rhs`` right-hand sides
(default automatic: 128 dynamic / 64 fixed; 0 = never) the native FP64 solve
is used because it is faster for few right-hand sides.

Parameters
----------
L_rfp : torch.Tensor, float64
B : torch.Tensor, shape (n, nrhs), float64
uplo : {'U', 'L'}, default 'U'
min_rhs : int or None, default None
mantissa_bits : int or None, default None
workspace_bytes : int, default 0
mem_budget_bytes : int, default 0

Returns
-------
None
)pbdoc"
    );

    m.def(
        "oz_gemm",
        kf::cuda::bindings::entry(&py_oz_gemm),
        py::arg("C"),
        py::arg("A"),
        py::arg("B"),
        py::kw_only(),
        py::arg("alpha") = 1.0,
        py::arg("beta") = 0.0,
        py::arg("mantissa_bits") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "C = alpha * A @ B.T + beta * C in place, with Ozaki-II emulated FP64."
    );

    m.def(
        "oz_syrk",
        kf::cuda::bindings::entry(&py_oz_syrk),
        py::arg("C"),
        py::arg("A"),
        py::kw_only(),
        py::arg("alpha") = 1.0,
        py::arg("beta") = 0.0,
        py::arg("mantissa_bits") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "Lower triangle of C = alpha * A @ A.T + beta * C in place."
    );

    m.def(
        "oz_trsm",
        kf::cuda::bindings::entry(&py_oz_trsm),
        py::arg("L"),
        py::arg("X"),
        py::kw_only(),
        py::arg("trans") = false,
        py::arg("mantissa_bits") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "Solve L Y = X (or L.T Y = X) for a lower triangular L, overwriting X with Y."
    );

    m.def(
        "oz_potrf",
        kf::cuda::bindings::entry(&py_oz_potrf),
        py::arg("A"),
        py::kw_only(),
        py::arg("mantissa_bits") = 0,
        py::call_guard<py::gil_scoped_release>(),
        "Lower Cholesky factor in place; returns the order of the first bad minor, or 0."
    );

    m.def(
        "oz_available",
        kf::cuda::bindings::entry(&py_oz_available),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Return True if the build and loaded cuBLAS support Ozaki-II FP64 emulation (>= 13.7).
)pbdoc"
    );

    m.def(
        "cublas_version",
        kf::cuda::bindings::entry(&py_cublas_version),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Return the runtime cuBLAS version as ``(major, minor, patch)``.
)pbdoc"
    );

    m.def(
        "set_oz_mantissa_bits",
        kf::cuda::bindings::entry(&py_set_oz_mantissa_bits),
        py::arg("bits") = 0,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Set default Ozaki-II mantissa precision on the current CUDA device (0 = automatic).
)pbdoc"
    );

    m.def(
        "get_oz_mantissa_bits",
        kf::cuda::bindings::entry(&py_get_oz_mantissa_bits),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Return the default Ozaki-II mantissa precision on the current CUDA device (0 = automatic).
)pbdoc"
    );

    m.def(
        "release_oz_cache",
        kf::cuda::bindings::entry(&py_release_oz_cache),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Release cached Ozaki-II workspace and scratch GPU memory on the current CUDA device.
)pbdoc"
    );
}
