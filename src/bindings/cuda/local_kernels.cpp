// cuda_local_kernels_bindings.cpp — PyTorch-extension bindings for
// kf::fchl19 CUDA local kernel functions.
//
// Exposed Python functions (module: cuda_local_kernels):
//
//   kernel_full_symm(X, dX, Q, N, sigma)
//       X   : (nm, max_atoms, rep)                float32 CUDA
//       dX  : (nm, max_atoms, rep, 3*max_atoms)   float32 CUDA
//       Q   : (nm, max_atoms)                     int32   CUDA
//       N   : (nm,)                               int32   CUDA
//       sigma: float
//       → K_full : (nm+naq, nm+naq) float32 CUDA, fully symmetric
//
//   compute_alpha_desc(dX, N, alpha_F)
//       dX      : (nm, max_atoms, rep, 3*max_atoms) float32 CUDA
//       N       : (nm,)                             int32   CUDA
//       alpha_F : (naq,)                            float32 CUDA
//       → alpha_desc : (nm, max_atoms, rep) float32 CUDA
//
//   kernel_full_matvec(X1,dX1,Z1,N1, X2,Z2,N2, alpha_E,alpha_desc, sigma)
//       → (E_pred : (n1,) float32 CUDA,
//          F_pred : (naq1,) float32 CUDA)

#include "cuda/kernels/local_kernels.hpp"

#include "bindings/cuda/binding_utils.hpp"

#include <pybind11/stl.h>

#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

static void check_cuda_float32(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

static void check_cuda_int32(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(t.scalar_type() == torch::kInt32, name, " must be int32");
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

// ---------------------------------------------------------------------------
// kernel_full_symm
// ---------------------------------------------------------------------------

torch::Tensor kernel_gaussian_full_symm_local(
    torch::Tensor X,   // (nm, max_atoms, rep)
    torch::Tensor dX,  // (nm, max_atoms, rep, 3*max_atoms)
    torch::Tensor Q,   // (nm, max_atoms)
    torch::Tensor N,   // (nm,)
    double sigma
) {
    check_cuda_float32(X, "X");
    check_cuda_float32(dX, "dX");
    check_cuda_int32(Q, "Q");
    check_cuda_int32(N, "N");

    TORCH_CHECK_VALUE(X.dim() == 3, "X must be 3-D (nm, max_atoms, rep)");
    TORCH_CHECK_VALUE(dX.dim() == 4, "dX must be 4-D (nm, max_atoms, rep, 3*max_atoms)");
    TORCH_CHECK_VALUE(Q.dim() == 2, "Q must be 2-D (nm, max_atoms)");
    TORCH_CHECK_VALUE(N.dim() == 1, "N must be 1-D (nm,)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int nm = (int)X.size(0);
    int max_atoms = (int)X.size(1);
    int rep_size = (int)X.size(2);

    TORCH_CHECK_VALUE(dX.size(0) == nm, "dX.size(0) must equal nm");
    TORCH_CHECK_VALUE(dX.size(1) == max_atoms, "dX.size(1) must equal max_atoms");
    TORCH_CHECK_VALUE(dX.size(2) == rep_size, "dX.size(2) must equal rep_size");
    TORCH_CHECK_VALUE(dX.size(3) == 3 * max_atoms, "dX.size(3) must equal 3*max_atoms");
    TORCH_CHECK_VALUE(Q.size(0) == nm, "Q.size(0) must equal nm");
    TORCH_CHECK_VALUE(Q.size(1) == max_atoms, "Q.size(1) must equal max_atoms");
    TORCH_CHECK_VALUE(N.size(0) == nm, "N.size(0) must equal nm");

    // Compute naq = 3 * sum(N) on CPU
    auto N_cpu = N.cpu();
    const int *N_ptr = N_cpu.data_ptr<int>();
    int naq = 0;
    for (int m = 0; m < nm; m++) {
        int nm_ = N_ptr[m];
        if (nm_ > 0) naq += 3 * nm_;
    }

    long long BIG = (long long)nm + naq;
    auto K_full = torch::zeros({BIG, BIG}, X.options());

    kf::cuda::local::kernel_gaussian_full_symm_local_cu(
        X.data_ptr<float>(),
        dX.data_ptr<float>(),
        Q.data_ptr<int>(),
        N.data_ptr<int>(),
        K_full.data_ptr<float>(),
        (float)sigma,
        nm,
        max_atoms,
        rep_size,
        naq
    );

    return K_full;
}

// ---------------------------------------------------------------------------
// kernel_full_symm_rfp (energy+force in RFP packed format)
// ---------------------------------------------------------------------------

torch::Tensor kernel_gaussian_full_symm_rfp_local(
    torch::Tensor X,   // (nm, max_atoms, rep)
    torch::Tensor dX,  // (nm, max_atoms, rep, 3*max_atoms)
    torch::Tensor Q,   // (nm, max_atoms)
    torch::Tensor N,   // (nm,)
    double sigma
) {
    check_cuda_float32(X, "X");
    check_cuda_float32(dX, "dX");
    check_cuda_int32(Q, "Q");
    check_cuda_int32(N, "N");

    TORCH_CHECK_VALUE(X.dim() == 3, "X must be 3-D (nm, max_atoms, rep)");
    TORCH_CHECK_VALUE(dX.dim() == 4, "dX must be 4-D (nm, max_atoms, rep, 3*max_atoms)");
    TORCH_CHECK_VALUE(Q.dim() == 2, "Q must be 2-D (nm, max_atoms)");
    TORCH_CHECK_VALUE(N.dim() == 1, "N must be 1-D (nm,)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int nm = (int)X.size(0);
    int max_atoms = (int)X.size(1);
    int rep_size = (int)X.size(2);

    TORCH_CHECK_VALUE(dX.size(0) == nm, "dX.size(0) must equal nm");
    TORCH_CHECK_VALUE(dX.size(1) == max_atoms, "dX.size(1) must equal max_atoms");
    TORCH_CHECK_VALUE(dX.size(2) == rep_size, "dX.size(2) must equal rep_size");
    TORCH_CHECK_VALUE(dX.size(3) == 3 * max_atoms, "dX.size(3) must equal 3*max_atoms");
    TORCH_CHECK_VALUE(Q.size(0) == nm, "Q.size(0) must equal nm");
    TORCH_CHECK_VALUE(Q.size(1) == max_atoms, "Q.size(1) must equal max_atoms");
    TORCH_CHECK_VALUE(N.size(0) == nm, "N.size(0) must equal nm");

    auto N_cpu = N.cpu();
    const int *N_ptr = N_cpu.data_ptr<int>();
    int naq = 0;
    for (int m = 0; m < nm; m++) {
        int nm_ = N_ptr[m];
        if (nm_ > 0) naq += 3 * nm_;
    }

    long long BIG = (long long)nm + naq;
    long long nt = BIG * (BIG + 1) / 2;
    auto K_rfp = torch::zeros({nt}, X.options());

    kf::cuda::local::kernel_gaussian_full_symm_rfp_local_cu(
        X.data_ptr<float>(),
        dX.data_ptr<float>(),
        Q.data_ptr<int>(),
        N.data_ptr<int>(),
        K_rfp.data_ptr<float>(),
        (float)sigma,
        nm,
        max_atoms,
        rep_size,
        naq
    );

    return K_rfp;
}

// ---------------------------------------------------------------------------
// kernel_symm (energy-only K_EE)
// ---------------------------------------------------------------------------

torch::Tensor kernel_gaussian_symm_local(
    torch::Tensor X,  // (nm, max_atoms, rep)
    torch::Tensor Q,  // (nm, max_atoms)
    torch::Tensor N,  // (nm,)
    double sigma
) {
    check_cuda_float32(X, "X");
    check_cuda_int32(Q, "Q");
    check_cuda_int32(N, "N");

    TORCH_CHECK_VALUE(X.dim() == 3, "X must be 3-D (nm, max_atoms, rep)");
    TORCH_CHECK_VALUE(Q.dim() == 2, "Q must be 2-D (nm, max_atoms)");
    TORCH_CHECK_VALUE(N.dim() == 1, "N must be 1-D (nm,)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int nm = (int)X.size(0);
    int max_atoms = (int)X.size(1);
    int rep_size = (int)X.size(2);

    auto KEE = torch::zeros({nm, nm}, X.options());

    kf::cuda::local::kernel_gaussian_symm_local_cu(
        X.data_ptr<float>(),
        Q.data_ptr<int>(),
        N.data_ptr<int>(),
        KEE.data_ptr<float>(),
        (float)sigma,
        nm,
        max_atoms,
        rep_size
    );

    return KEE;
}

// ---------------------------------------------------------------------------
// kernel_symm_rfp (energy-only K_EE in RFP packed format)
// ---------------------------------------------------------------------------

torch::Tensor kernel_gaussian_symm_rfp_local(
    torch::Tensor X,  // (nm, max_atoms, rep)
    torch::Tensor Q,  // (nm, max_atoms)
    torch::Tensor N,  // (nm,)
    double sigma
) {
    check_cuda_float32(X, "X");
    check_cuda_int32(Q, "Q");
    check_cuda_int32(N, "N");

    TORCH_CHECK_VALUE(X.dim() == 3, "X must be 3-D (nm, max_atoms, rep)");
    TORCH_CHECK_VALUE(Q.dim() == 2, "Q must be 2-D (nm, max_atoms)");
    TORCH_CHECK_VALUE(N.dim() == 1, "N must be 1-D (nm,)");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int nm = (int)X.size(0);
    int max_atoms = (int)X.size(1);
    int rep_size = (int)X.size(2);

    long long nt = (long long)nm * (nm + 1) / 2;
    auto K_rfp = torch::zeros({nt}, X.options());

    kf::cuda::local::kernel_gaussian_symm_rfp_local_cu(
        X.data_ptr<float>(),
        Q.data_ptr<int>(),
        N.data_ptr<int>(),
        K_rfp.data_ptr<float>(),
        (float)sigma,
        nm,
        max_atoms,
        rep_size
    );

    return K_rfp;
}

// ---------------------------------------------------------------------------
// kernel (energy-only rectangular K_EE)
// ---------------------------------------------------------------------------

torch::Tensor kernel_gaussian_rect_local(
    torch::Tensor X1,  // (n1, max_atoms1, rep)
    torch::Tensor Z1,  // (n1, max_atoms1)
    torch::Tensor N1,  // (n1,)
    torch::Tensor X2,  // (n2, max_atoms2, rep)
    torch::Tensor Z2,  // (n2, max_atoms2)
    torch::Tensor N2,  // (n2,)
    double sigma
) {
    check_cuda_float32(X1, "X1");
    check_cuda_int32(Z1, "Z1");
    check_cuda_int32(N1, "N1");
    check_cuda_float32(X2, "X2");
    check_cuda_int32(Z2, "Z2");
    check_cuda_int32(N2, "N2");

    int n1 = (int)X1.size(0);
    int max_atoms1 = (int)X1.size(1);
    int rep_size = (int)X1.size(2);
    int n2 = (int)X2.size(0);
    int max_atoms2 = (int)X2.size(1);

    TORCH_CHECK_VALUE(X2.size(2) == rep_size, "rep_size must match between X1 and X2");

    auto KEE = torch::zeros({n1, n2}, X1.options());

    kf::cuda::local::kernel_gaussian_rect_local_cu(
        X1.data_ptr<float>(),
        Z1.data_ptr<int>(),
        N1.data_ptr<int>(),
        X2.data_ptr<float>(),
        Z2.data_ptr<int>(),
        N2.data_ptr<int>(),
        KEE.data_ptr<float>(),
        (float)sigma,
        n1,
        n2,
        max_atoms1,
        max_atoms2,
        rep_size
    );

    return KEE;
}

// ---------------------------------------------------------------------------
// compute_alpha_desc
// ---------------------------------------------------------------------------

torch::Tensor compute_alpha_desc_local(
    torch::Tensor dX,  // (nm, max_atoms, rep, 3*max_atoms)
    torch::Tensor N,   // (nm,)
    torch::Tensor alpha_F
)  // (naq,)
{
    check_cuda_float32(dX, "dX");
    check_cuda_int32(N, "N");
    check_cuda_float32(alpha_F, "alpha_F");

    TORCH_CHECK_VALUE(dX.dim() == 4, "dX must be 4-D (nm, max_atoms, rep, 3*max_atoms)");
    TORCH_CHECK_VALUE(N.dim() == 1, "N must be 1-D (nm,)");
    TORCH_CHECK_VALUE(alpha_F.dim() == 1, "alpha_F must be 1-D (naq,)");

    int nm = (int)dX.size(0);
    int max_atoms = (int)dX.size(1);
    int rep_size = (int)dX.size(2);
    int naq = (int)alpha_F.size(0);

    TORCH_CHECK_VALUE(N.size(0) == nm, "N.size(0) must equal nm");
    TORCH_CHECK_VALUE(dX.size(3) == 3 * max_atoms, "dX.size(3) must equal 3*max_atoms");

    // Output: (nm, max_atoms, rep)
    auto alpha_desc = torch::zeros({nm, max_atoms, rep_size}, dX.options());

    kf::cuda::local::compute_alpha_desc_local_cu(
        dX.data_ptr<float>(),
        alpha_F.data_ptr<float>(),
        N.data_ptr<int>(),
        alpha_desc.data_ptr<float>(),
        nm,
        max_atoms,
        rep_size,
        naq
    );

    return alpha_desc;
}

// ---------------------------------------------------------------------------
// kernel_full_matvec
// ---------------------------------------------------------------------------

std::pair<torch::Tensor, torch::Tensor> kernel_gaussian_full_matvec_local(
    torch::Tensor X1,          // (n1, max_atoms1, rep)
    torch::Tensor dX1,         // (n1, max_atoms1, rep, 3*max_atoms1)
    torch::Tensor Z1,          // (n1, max_atoms1)
    torch::Tensor N1,          // (n1,)
    torch::Tensor X2,          // (n2, max_atoms2, rep)
    torch::Tensor Z2,          // (n2, max_atoms2)
    torch::Tensor N2,          // (n2,)
    torch::Tensor alpha_E,     // (n2,)
    torch::Tensor alpha_desc,  // (n2, max_atoms2, rep)
    double sigma
) {
    check_cuda_float32(X1, "X1");
    check_cuda_float32(dX1, "dX1");
    check_cuda_int32(Z1, "Z1");
    check_cuda_int32(N1, "N1");
    check_cuda_float32(X2, "X2");
    check_cuda_int32(Z2, "Z2");
    check_cuda_int32(N2, "N2");
    check_cuda_float32(alpha_E, "alpha_E");
    check_cuda_float32(alpha_desc, "alpha_desc");

    TORCH_CHECK_VALUE(X1.dim() == 3, "X1 must be 3-D");
    TORCH_CHECK_VALUE(dX1.dim() == 4, "dX1 must be 4-D");
    TORCH_CHECK_VALUE(Z1.dim() == 2, "Z1 must be 2-D");
    TORCH_CHECK_VALUE(N1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(X2.dim() == 3, "X2 must be 3-D");
    TORCH_CHECK_VALUE(Z2.dim() == 2, "Z2 must be 2-D");
    TORCH_CHECK_VALUE(N2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(alpha_E.dim() == 1, "alpha_E must be 1-D");
    TORCH_CHECK_VALUE(alpha_desc.dim() == 3, "alpha_desc must be 3-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int n1 = (int)X1.size(0);
    int max_atoms1 = (int)X1.size(1);
    int rep_size = (int)X1.size(2);
    int n2 = (int)X2.size(0);
    int max_atoms2 = (int)X2.size(1);

    TORCH_CHECK_VALUE(X2.size(2) == rep_size, "rep_size must match between X1 and X2");

    // Compute naq1 = 3 * sum(N1)
    auto N_q_cpu = N1.cpu();
    const int *Nq_ptr = N_q_cpu.data_ptr<int>();
    int naq1 = 0;
    for (int m = 0; m < n1; m++) {
        int n = Nq_ptr[m];
        if (n > 0) naq1 += 3 * n;
    }

    auto opts = X1.options();
    auto E_pred = torch::zeros({n1}, opts);
    auto F_pred = torch::zeros({naq1}, opts);

    kf::cuda::local::kernel_gaussian_full_matvec_local_cu(
        X1.data_ptr<float>(),
        dX1.data_ptr<float>(),
        Z1.data_ptr<int>(),
        N1.data_ptr<int>(),
        X2.data_ptr<float>(),
        Z2.data_ptr<int>(),
        N2.data_ptr<int>(),
        alpha_E.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        E_pred.data_ptr<float>(),
        F_pred.data_ptr<float>(),
        (float)sigma,
        n1,
        n2,
        max_atoms1,
        max_atoms2,
        rep_size,
        naq1
    );

    return {E_pred, F_pred};
}

// ---------------------------------------------------------------------------
// precompute_train
// ---------------------------------------------------------------------------

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> precompute_train_local(
    torch::Tensor X2,       // (n2, max_atoms2, rep)
    torch::Tensor Z2,       // (n2, max_atoms2)  — unused here but kept for API symmetry
    torch::Tensor N2,       // (n2,)
    torch::Tensor alpha_E,  // (n2,)
    torch::Tensor alpha_desc
)  // (n2, max_atoms2, rep)
{
    check_cuda_float32(X2, "X2");
    check_cuda_int32(N2, "N2");
    check_cuda_float32(alpha_E, "alpha_E");
    check_cuda_float32(alpha_desc, "alpha_desc");

    TORCH_CHECK_VALUE(X2.dim() == 3, "X2 must be 3-D (n2, max_atoms2, rep)");
    TORCH_CHECK_VALUE(N2.dim() == 1, "N2 must be 1-D (n2,)");
    TORCH_CHECK_VALUE(alpha_E.dim() == 1, "alpha_E must be 1-D (n2,)");
    TORCH_CHECK_VALUE(alpha_desc.dim() == 3, "alpha_desc must be 3-D (n2, max_atoms2, rep)");

    int n2 = (int)X2.size(0);
    int max_atoms2 = (int)X2.size(1);
    int rep_size = (int)X2.size(2);
    int N_t_flat = n2 * max_atoms2;

    auto opts = X2.options();
    auto norms_t = torch::empty({N_t_flat}, opts);
    auto S_adF = torch::empty({N_t_flat}, opts);
    auto alpha_E_t = torch::empty({N_t_flat}, opts);
    auto combined_t = torch::empty({N_t_flat, rep_size}, opts);

    kf::cuda::local::kernel_gaussian_precompute_train_local_cu(
        X2.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        alpha_E.data_ptr<float>(),
        N2.data_ptr<int>(),
        norms_t.data_ptr<float>(),
        S_adF.data_ptr<float>(),
        alpha_E_t.data_ptr<float>(),
        combined_t.data_ptr<float>(),
        n2,
        max_atoms2,
        rep_size
    );

    return {norms_t, S_adF, alpha_E_t, combined_t};
}

// ---------------------------------------------------------------------------
// kernel_full_matvec_cached
// ---------------------------------------------------------------------------

std::pair<torch::Tensor, torch::Tensor> kernel_gaussian_full_matvec_cached_local(
    torch::Tensor X1,          // (n1, max_atoms1, rep)
    torch::Tensor dX1,         // (n1, max_atoms1, rep, 3*max_atoms1)
    torch::Tensor Z1,          // (n1, max_atoms1)
    torch::Tensor N1,          // (n1,)
    torch::Tensor X2,          // (n2, max_atoms2, rep)
    torch::Tensor Z2,          // (n2, max_atoms2)
    torch::Tensor N2,          // (n2,)
    torch::Tensor alpha_E,     // (n2,)
    torch::Tensor alpha_desc,  // (n2, max_atoms2, rep)
    torch::Tensor norms_t,     // (n2 * max_atoms2,)   precomputed
    torch::Tensor S_adF,       // (n2 * max_atoms2,)   precomputed
    torch::Tensor alpha_E_t,   // (n2 * max_atoms2,)   precomputed
    torch::Tensor combined_t,  // (n2 * max_atoms2, rep) precomputed
    double sigma
) {
    check_cuda_float32(X1, "X1");
    check_cuda_float32(dX1, "dX1");
    check_cuda_int32(Z1, "Z1");
    check_cuda_int32(N1, "N1");
    check_cuda_float32(X2, "X2");
    check_cuda_int32(Z2, "Z2");
    check_cuda_int32(N2, "N2");
    check_cuda_float32(alpha_E, "alpha_E");
    check_cuda_float32(alpha_desc, "alpha_desc");
    check_cuda_float32(norms_t, "norms_t");
    check_cuda_float32(S_adF, "S_adF");
    check_cuda_float32(alpha_E_t, "alpha_E_t");
    check_cuda_float32(combined_t, "combined_t");

    TORCH_CHECK_VALUE(X1.dim() == 3, "X1 must be 3-D");
    TORCH_CHECK_VALUE(dX1.dim() == 4, "dX1 must be 4-D");
    TORCH_CHECK_VALUE(Z1.dim() == 2, "Z1 must be 2-D");
    TORCH_CHECK_VALUE(N1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(X2.dim() == 3, "X2 must be 3-D");
    TORCH_CHECK_VALUE(Z2.dim() == 2, "Z2 must be 2-D");
    TORCH_CHECK_VALUE(N2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(alpha_E.dim() == 1, "alpha_E must be 1-D");
    TORCH_CHECK_VALUE(alpha_desc.dim() == 3, "alpha_desc must be 3-D");
    TORCH_CHECK_VALUE(norms_t.dim() == 1, "norms_t must be 1-D");
    TORCH_CHECK_VALUE(S_adF.dim() == 1, "S_adF must be 1-D");
    TORCH_CHECK_VALUE(alpha_E_t.dim() == 1, "alpha_E_t must be 1-D");
    TORCH_CHECK_VALUE(combined_t.dim() == 2, "combined_t must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int n1 = (int)X1.size(0);
    int max_atoms1 = (int)X1.size(1);
    int rep_size = (int)X1.size(2);
    int n2 = (int)X2.size(0);
    int max_atoms2 = (int)X2.size(1);

    TORCH_CHECK_VALUE(X2.size(2) == rep_size, "rep_size must match between X1 and X2");

    // Compute naq1 = 3 * sum(N1)
    auto N_q_cpu = N1.cpu();
    const int *Nq_ptr = N_q_cpu.data_ptr<int>();
    int naq1 = 0;
    for (int m = 0; m < n1; m++) {
        int n = Nq_ptr[m];
        if (n > 0) naq1 += 3 * n;
    }

    auto opts = X1.options();
    auto E_pred = torch::zeros({n1}, opts);
    auto F_pred = torch::zeros({naq1}, opts);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Z1.device().index()).stream();

    kf::cuda::local::kernel_gaussian_full_matvec_cached_local_cu(
        X1.data_ptr<float>(),
        dX1.data_ptr<float>(),
        Z1.data_ptr<int>(),
        N1.data_ptr<int>(),
        X2.data_ptr<float>(),
        Z2.data_ptr<int>(),
        N2.data_ptr<int>(),
        alpha_E.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        norms_t.data_ptr<float>(),
        S_adF.data_ptr<float>(),
        alpha_E_t.data_ptr<float>(),
        combined_t.data_ptr<float>(),
        E_pred.data_ptr<float>(),
        F_pred.data_ptr<float>(),
        stream,
        (float)sigma,
        n1,
        n2,
        max_atoms1,
        max_atoms2,
        rep_size,
        naq1
    );

    return {E_pred, F_pred};
}

void kernel_gaussian_full_matvec_cached_graph_local(
    torch::Tensor X1, torch::Tensor dX1, torch::Tensor Z1, torch::Tensor N1, torch::Tensor X2,
    torch::Tensor Z2, torch::Tensor N2, torch::Tensor alpha_E, torch::Tensor alpha_desc,
    torch::Tensor norms_t, torch::Tensor S_adF, torch::Tensor alpha_E_t, torch::Tensor combined_t,
    std::vector<torch::Tensor> query_indices_by_group, std::vector<int> query_counts_by_group,
    torch::Tensor E_pred, torch::Tensor F_pred, double sigma
) {
    check_cuda_float32(X1, "X1");
    check_cuda_float32(dX1, "dX1");
    check_cuda_int32(Z1, "Z1");
    check_cuda_int32(N1, "N1");
    check_cuda_float32(X2, "X2");
    check_cuda_int32(Z2, "Z2");
    check_cuda_int32(N2, "N2");
    check_cuda_float32(alpha_E, "alpha_E");
    check_cuda_float32(alpha_desc, "alpha_desc");
    check_cuda_float32(norms_t, "norms_t");
    check_cuda_float32(S_adF, "S_adF");
    check_cuda_float32(alpha_E_t, "alpha_E_t");
    check_cuda_float32(combined_t, "combined_t");
    check_cuda_float32(E_pred, "E_pred");
    check_cuda_float32(F_pred, "F_pred");

    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int n1 = (int)X1.size(0);
    int max_atoms1 = (int)X1.size(1);
    int rep_size = (int)X1.size(2);
    int n2 = (int)X2.size(0);
    int max_atoms2 = (int)X2.size(1);
    TORCH_CHECK_VALUE(X2.size(2) == rep_size, "rep_size must match between X1 and X2");
    TORCH_CHECK_VALUE(E_pred.dim() == 1 && E_pred.size(0) == n1, "E_pred has wrong shape");

    int naq1 = (int)F_pred.size(0);
    TORCH_CHECK_VALUE(F_pred.dim() == 1 && F_pred.size(0) == naq1, "F_pred has wrong shape");
    TORCH_CHECK_VALUE(
        (int)query_indices_by_group.size() == (int)query_counts_by_group.size(),
        "query_indices_by_group and query_counts_by_group must match"
    );
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Z1.device().index()).stream();

    std::vector<const int *> query_index_ptrs;
    query_index_ptrs.reserve(query_indices_by_group.size());
    for (size_t i = 0; i < query_indices_by_group.size(); i++) {
        const torch::Tensor &idx = query_indices_by_group[i];
        check_cuda_int32(idx, "query_indices_by_group[i]");
        TORCH_CHECK_VALUE(idx.dim() == 1, "query_indices_by_group[i] must be 1-D");
        query_index_ptrs.push_back(idx.data_ptr<int>());
    }

    kf::cuda::local::kernel_gaussian_full_matvec_cached_graph_local_cu(
        X1.data_ptr<float>(),
        dX1.data_ptr<float>(),
        Z1.data_ptr<int>(),
        N1.data_ptr<int>(),
        X2.data_ptr<float>(),
        Z2.data_ptr<int>(),
        N2.data_ptr<int>(),
        alpha_E.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        norms_t.data_ptr<float>(),
        S_adF.data_ptr<float>(),
        alpha_E_t.data_ptr<float>(),
        combined_t.data_ptr<float>(),
        query_index_ptrs.data(),
        query_counts_by_group.data(),
        (int)query_index_ptrs.size(),
        E_pred.data_ptr<float>(),
        F_pred.data_ptr<float>(),
        stream,
        (float)sigma,
        n1,
        n2,
        max_atoms1,
        max_atoms2,
        rep_size,
        naq1
    );
}

void kernel_gaussian_full_matvec_cached_graph_with_offsets_local(
    torch::Tensor X1, torch::Tensor dX1, torch::Tensor Z1, torch::Tensor N1, torch::Tensor offs_q,
    torch::Tensor X2, torch::Tensor Z2, torch::Tensor N2, torch::Tensor alpha_E,
    torch::Tensor alpha_desc, torch::Tensor norms_t, torch::Tensor S_adF, torch::Tensor alpha_E_t,
    torch::Tensor combined_t, std::vector<torch::Tensor> query_indices_by_group,
    std::vector<int> query_counts_by_group, torch::Tensor E_pred, torch::Tensor F_pred, double sigma
) {
    check_cuda_float32(X1, "X1");
    check_cuda_float32(dX1, "dX1");
    check_cuda_int32(Z1, "Z1");
    check_cuda_int32(N1, "N1");
    check_cuda_int32(offs_q, "offs_q");
    check_cuda_float32(X2, "X2");
    check_cuda_int32(Z2, "Z2");
    check_cuda_int32(N2, "N2");
    check_cuda_float32(alpha_E, "alpha_E");
    check_cuda_float32(alpha_desc, "alpha_desc");
    check_cuda_float32(norms_t, "norms_t");
    check_cuda_float32(S_adF, "S_adF");
    check_cuda_float32(alpha_E_t, "alpha_E_t");
    check_cuda_float32(combined_t, "combined_t");
    check_cuda_float32(E_pred, "E_pred");
    check_cuda_float32(F_pred, "F_pred");

    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    int n1 = (int)X1.size(0);
    int max_atoms1 = (int)X1.size(1);
    int rep_size = (int)X1.size(2);
    int n2 = (int)X2.size(0);
    int max_atoms2 = (int)X2.size(1);
    TORCH_CHECK_VALUE(X2.size(2) == rep_size, "rep_size must match between X1 and X2");
    TORCH_CHECK_VALUE(offs_q.dim() == 1 && offs_q.size(0) == n1, "offs_q has wrong shape");
    TORCH_CHECK_VALUE(E_pred.dim() == 1 && E_pred.size(0) == n1, "E_pred has wrong shape");

    int naq1 = (int)F_pred.size(0);
    TORCH_CHECK_VALUE(F_pred.dim() == 1 && F_pred.size(0) == naq1, "F_pred has wrong shape");
    TORCH_CHECK_VALUE(
        (int)query_indices_by_group.size() == (int)query_counts_by_group.size(),
        "query_indices_by_group and query_counts_by_group must match"
    );
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(Z1.device().index()).stream();

    std::vector<const int *> query_index_ptrs;
    query_index_ptrs.reserve(query_indices_by_group.size());
    for (size_t i = 0; i < query_indices_by_group.size(); i++) {
        const torch::Tensor &idx = query_indices_by_group[i];
        check_cuda_int32(idx, "query_indices_by_group[i]");
        TORCH_CHECK_VALUE(idx.dim() == 1, "query_indices_by_group[i] must be 1-D");
        query_index_ptrs.push_back(idx.data_ptr<int>());
    }

    kf::cuda::local::kernel_gaussian_full_matvec_cached_graph_local_offsets_cu(
        X1.data_ptr<float>(),
        dX1.data_ptr<float>(),
        Z1.data_ptr<int>(),
        N1.data_ptr<int>(),
        offs_q.data_ptr<int>(),
        X2.data_ptr<float>(),
        Z2.data_ptr<int>(),
        N2.data_ptr<int>(),
        alpha_E.data_ptr<float>(),
        alpha_desc.data_ptr<float>(),
        norms_t.data_ptr<float>(),
        S_adF.data_ptr<float>(),
        alpha_E_t.data_ptr<float>(),
        combined_t.data_ptr<float>(),
        query_index_ptrs.data(),
        query_counts_by_group.data(),
        (int)query_index_ptrs.size(),
        E_pred.data_ptr<float>(),
        F_pred.data_ptr<float>(),
        stream,
        (float)sigma,
        n1,
        n2,
        max_atoms1,
        max_atoms2,
        rep_size,
        naq1
    );
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

PYBIND11_MODULE(cuda_local_kernels, m) {
    m.doc() = "CUDA Gaussian kernels for local descriptors (private; use "
              "kernelforge.cuda.kernels.local).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "kernel_full_symm",
        kf::cuda::bindings::entry(&kernel_gaussian_full_symm_local),
        py::arg("X"),
        py::arg("dX"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric local energy + force kernel.

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, max_atoms, rep_size)
Z : torch.Tensor, shape (n, max_atoms), int32
N : torch.Tensor, shape (n,), int32
dX : torch.Tensor, shape (n, max_atoms, rep_size, 3 max_atoms)
sigma : float

Returns
-------
K : torch.Tensor
)pbdoc"
    );

    m.def(
        "kernel_full_symm_rfp",
        kf::cuda::bindings::entry(&kernel_gaussian_full_symm_rfp_local),
        py::arg("X"),
        py::arg("dX"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric local energy + force kernel in RFP storage (TRANSR='N', UPLO='U').

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, max_atoms, rep_size)
Z : torch.Tensor, shape (n, max_atoms), int32
N : torch.Tensor, shape (n,), int32
dX : torch.Tensor
sigma : float

Returns
-------
K_rfp : torch.Tensor
)pbdoc"
    );

    m.def(
        "kernel_symm",
        kf::cuda::bindings::entry(&kernel_gaussian_symm_local),
        py::arg("X"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric local kernel.

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, max_atoms, rep_size)
Z : torch.Tensor, shape (n, max_atoms), int32
N : torch.Tensor, shape (n,), int32
sigma : float

Returns
-------
K : torch.Tensor, shape (n, n)
)pbdoc"
    );

    m.def(
        "kernel_symm_rfp",
        kf::cuda::bindings::entry(&kernel_gaussian_symm_rfp_local),
        py::arg("X"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric local kernel in RFP storage (TRANSR='N', UPLO='U').

All tensors on one CUDA device (float32).

Parameters
----------
X : torch.Tensor, shape (n, max_atoms, rep_size)
Z : torch.Tensor, shape (n, max_atoms), int32
N : torch.Tensor, shape (n,), int32
sigma : float

Returns
-------
K_rfp : torch.Tensor, shape (n (n + 1) / 2,)
)pbdoc"
    );

    m.def(
        "kernel",
        kf::cuda::bindings::entry(&kernel_gaussian_rect_local),
        py::arg("X1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Local kernel between two sets.

All tensors on one CUDA device (float32).

Parameters
----------
X1 : torch.Tensor, shape (n1, max_atoms, rep_size)
Z1 : torch.Tensor, shape (n1, max_atoms), int32
N1 : torch.Tensor, shape (n1,), int32
X2 : torch.Tensor, shape (n2, max_atoms, rep_size)
Z2 : torch.Tensor, shape (n2, max_atoms), int32
N2 : torch.Tensor, shape (n2,), int32
sigma : float

Returns
-------
K : torch.Tensor, shape (n1, n2)
)pbdoc"
    );

    m.def(
        "compute_alpha_desc",
        kf::cuda::bindings::entry(&compute_alpha_desc_local),
        py::arg("dX"),
        py::arg("N"),
        py::arg("alpha"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Project force weights into descriptor space for ``kernel_full_matvec``.

All tensors on one CUDA device (float32).

Parameters
----------
dX : torch.Tensor
N : torch.Tensor, int32
alpha : torch.Tensor, shape (3 sum(N),)

Returns
-------
alpha_desc : torch.Tensor, shape (n, max_atoms, rep_size)
)pbdoc"
    );

    m.def(
        "kernel_full_matvec",
        kf::cuda::bindings::entry(&kernel_gaussian_full_matvec_local),
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Energies and forces from the combined local kernel without forming it.

All tensors on one CUDA device (float32).

Parameters
----------
X1 : torch.Tensor, shape (n1, max_atoms, rep_size)
Z1 : torch.Tensor, shape (n1, max_atoms), int32
N1 : torch.Tensor, shape (n1,), int32
dX1 : torch.Tensor
X2 : torch.Tensor, shape (n2, max_atoms, rep_size)
Z2 : torch.Tensor, shape (n2, max_atoms), int32
N2 : torch.Tensor, shape (n2,), int32
alpha_E : torch.Tensor, shape (n2,)
alpha_desc : torch.Tensor
sigma : float

Returns
-------
E : torch.Tensor, shape (n1,)
F : torch.Tensor, shape (3 sum(N1),)
)pbdoc"
    );

    m.def(
        "_precompute_train",
        kf::cuda::bindings::entry(&precompute_train_local),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        R"doc(
Precompute training-side constants for repeated inference (e.g. MD simulation).

These three tensors are fixed as long as X2, alpha_E, and alpha_desc do not
change.  Pass the returned tensors to ``kernel_full_matvec_cached``
at every inference step to avoid recomputing them.

Parameters
----------
X2 : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA
Z2 : torch.Tensor, shape (n2, max_atoms2), int32, CUDA
N2 : torch.Tensor, shape (n2,), int32, CUDA
alpha_E : torch.Tensor, shape (n2,), float32, CUDA
alpha_desc : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA

Returns
-------
norms_t : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
    Precomputed squared norms ||X2[t]||^2.
S_adF : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
    Precomputed dot products X2[t] · alpha_desc[t].
alpha_E_t : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
    Atom-expanded energy dual coefficients alpha_E[mol(t)].
combined_t : torch.Tensor, shape (n2 * max_atoms2, rep), float32, CUDA
    Precomputed combined matrix alpha_desc + alpha_E_t[t] * X2.
)doc",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_kernel_full_matvec_cached",
        kf::cuda::bindings::entry(&kernel_gaussian_full_matvec_cached_local),
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        py::arg("norms_t"),
        py::arg("S_adF"),
        py::arg("alpha_E_t"),
        py::arg("combined_t"),
        py::arg("sigma"),
        R"doc(
Cached variant of kernel_full_matvec for repeated inference.

Compared to ``kernel_full_matvec``, this version accepts four
precomputed training-side tensors (from ``precompute_train``) and avoids
recomputing them on every call.  Significantly faster for MD simulations where
the training set is fixed across all steps.

Parameters
----------
X1 : torch.Tensor, shape (n1, max_atoms1, rep), float32, CUDA
dX1 : torch.Tensor, shape (n1, max_atoms1, rep, 3*max_atoms1), float32, CUDA
Z1 : torch.Tensor, shape (n1, max_atoms1), int32, CUDA
N1 : torch.Tensor, shape (n1,), int32, CUDA
X2 : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA
Z2 : torch.Tensor, shape (n2, max_atoms2), int32, CUDA
N2 : torch.Tensor, shape (n2,), int32, CUDA
alpha_E : torch.Tensor, shape (n2,), float32, CUDA
alpha_desc : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA
norms_t : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
S_adF : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
combined_t : torch.Tensor, shape (n2 * max_atoms2, rep), float32, CUDA
sigma : float

Returns
-------
E_pred : torch.Tensor, shape (n1,), float32, CUDA
F_pred : torch.Tensor, shape (naq1,), float32, CUDA  (flat Cartesian forces)
)doc",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_kernel_full_matvec_cached_graph",
        kf::cuda::bindings::entry(&kernel_gaussian_full_matvec_cached_graph_local),
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        py::arg("norms_t"),
        py::arg("S_adF"),
        py::arg("alpha_E_t"),
        py::arg("combined_t"),
        py::arg("query_indices_by_group"),
        py::arg("query_counts_by_group"),
        py::arg("E_pred"),
        py::arg("F_pred"),
        py::arg("sigma"),
        R"doc(
Graph-capture-friendly cached matvec variant.

This variant reuses caller-provided output tensors and precomputed per-element
query index tensors, avoiding internal device-to-host synchronization so it can
be captured inside a CUDA graph for repeated fixed-shape inference.
)doc",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "_kernel_full_matvec_cached_graph_with_offsets",
        kf::cuda::bindings::entry(&kernel_gaussian_full_matvec_cached_graph_with_offsets_local),
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("offs_q"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_E"),
        py::arg("alpha_desc"),
        py::arg("norms_t"),
        py::arg("S_adF"),
        py::arg("alpha_E_t"),
        py::arg("combined_t"),
        py::arg("query_indices_by_group"),
        py::arg("query_counts_by_group"),
        py::arg("E_pred"),
        py::arg("F_pred"),
        py::arg("sigma"),
        R"doc(
Graph-capture-friendly cached matvec variant with caller-provided query offsets.

This avoids the remaining internal query-offset host synchronization so the
full cached inference path can be captured and replayed safely.
)doc",
        py::call_guard<py::gil_scoped_release>()
    );
}
