#include "cuda/kernels/fchl18_kernel.hpp"

#include "bindings/cuda/binding_utils.hpp"
#include "common/rfp_index.hpp"
#include "core/kernels/fchl18_params.hpp"

#include <torch/extension.h>

namespace py = pybind11;

namespace {

void check_cuda_int32(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(t.scalar_type() == torch::kInt32, name, " must be int32");
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

void check_cuda_floating(const torch::Tensor &t, const char *name) {
    TORCH_CHECK_VALUE(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK_VALUE(
        t.scalar_type() == torch::kFloat32 || t.scalar_type() == torch::kFloat64,
        name,
        " must be float32 or float64"
    );
    TORCH_CHECK_VALUE(t.is_contiguous(), name, " must be contiguous");
}

torch::Tensor kernel_gaussian(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor x2, torch::Tensor n2,
    torch::Tensor nn2, double sigma, double two_body_scaling, double two_body_width,
    double two_body_power, double three_body_scaling, double three_body_width,
    double three_body_power, double cut_start, double cut_distance, int fourier_order, bool use_atm,
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x1, "X1");
    check_cuda_floating(x2, "X2");
    check_cuda_int32(n1, "N1");
    check_cuda_int32(n2, "N2");
    check_cuda_int32(nn1, "NN1");
    check_cuda_int32(nn2, "NN2");

    TORCH_CHECK_VALUE(x1.scalar_type() == x2.scalar_type(), "X1 and X2 dtype must match");
    TORCH_CHECK_VALUE(x1.dim() == 4, "X1 must be 4-D");
    TORCH_CHECK_VALUE(x2.dim() == 4, "X2 must be 4-D");
    TORCH_CHECK_VALUE(x1.size(2) == 5, "X1.size(2) must equal 5");
    TORCH_CHECK_VALUE(x2.size(2) == 5, "X2.size(2) must equal 5");
    TORCH_CHECK_VALUE(n1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(n2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(nn1.dim() == 2, "NN1 must be 2-D");
    TORCH_CHECK_VALUE(nn2.dim() == 2, "NN2 must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm1 = static_cast<int>(x1.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size2 = static_cast<int>(x2.size(1));

    TORCH_CHECK_VALUE(x1.size(3) == max_size1, "X1 shape must be (nm1, max_size1, 5, max_size1)");
    TORCH_CHECK_VALUE(x2.size(3) == max_size2, "X2 shape must be (nm2, max_size2, 5, max_size2)");
    TORCH_CHECK_VALUE(n1.size(0) == nm1, "N1.size(0) must equal X1.size(0)");
    TORCH_CHECK_VALUE(n2.size(0) == nm2, "N2.size(0) must equal X2.size(0)");
    TORCH_CHECK_VALUE(nn1.size(0) == nm1 && nn1.size(1) == max_size1, "NN1 shape mismatch");
    TORCH_CHECK_VALUE(nn2.size(0) == nm2 && nn2.size(1) == max_size2, "NN2 shape mismatch");

    auto K = torch::empty({nm1, nm2}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_rect_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            K.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_rect_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            K.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K;
}

torch::Tensor kernel_gaussian_matvec(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor x2, torch::Tensor n2,
    torch::Tensor nn2, torch::Tensor alpha, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    check_cuda_floating(x1, "X1");
    check_cuda_floating(x2, "X2");
    check_cuda_floating(alpha, "alpha");
    check_cuda_int32(n1, "N1");
    check_cuda_int32(n2, "N2");
    check_cuda_int32(nn1, "NN1");
    check_cuda_int32(nn2, "NN2");

    TORCH_CHECK_VALUE(x1.scalar_type() == x2.scalar_type(), "X1 and X2 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == alpha.scalar_type(), "alpha dtype must match X1");
    TORCH_CHECK_VALUE(x1.dim() == 4, "X1 must be 4-D");
    TORCH_CHECK_VALUE(x2.dim() == 4, "X2 must be 4-D");
    TORCH_CHECK_VALUE(x1.size(2) == 5, "X1.size(2) must equal 5");
    TORCH_CHECK_VALUE(x2.size(2) == 5, "X2.size(2) must equal 5");
    TORCH_CHECK_VALUE(n1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(n2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(nn1.dim() == 2, "NN1 must be 2-D");
    TORCH_CHECK_VALUE(nn2.dim() == 2, "NN2 must be 2-D");
    TORCH_CHECK_VALUE(alpha.dim() == 1, "alpha must be 1-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm1 = static_cast<int>(x1.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size2 = static_cast<int>(x2.size(1));

    TORCH_CHECK_VALUE(x1.size(3) == max_size1, "X1 shape must be (nm1, max_size1, 5, max_size1)");
    TORCH_CHECK_VALUE(x2.size(3) == max_size2, "X2 shape must be (nm2, max_size2, 5, max_size2)");
    TORCH_CHECK_VALUE(n1.size(0) == nm1, "N1.size(0) must equal X1.size(0)");
    TORCH_CHECK_VALUE(n2.size(0) == nm2, "N2.size(0) must equal X2.size(0)");
    TORCH_CHECK_VALUE(nn1.size(0) == nm1 && nn1.size(1) == max_size1, "NN1 shape mismatch");
    TORCH_CHECK_VALUE(nn2.size(0) == nm2 && nn2.size(1) == max_size2, "NN2 shape mismatch");
    TORCH_CHECK_VALUE(alpha.size(0) == nm2, "alpha.size(0) must equal X2.size(0)");

    auto E = torch::empty({nm1}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_rect_matvec_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            alpha.data_ptr<float>(),
            E.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_rect_matvec_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            alpha.data_ptr<double>(),
            E.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return E;
}

torch::Tensor kernel_gaussian_symm(
    torch::Tensor x, torch::Tensor n, torch::Tensor nn, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    check_cuda_floating(x, "X");
    check_cuda_int32(n, "N");
    check_cuda_int32(nn, "NN");

    TORCH_CHECK_VALUE(x.dim() == 4, "X must be 4-D");
    TORCH_CHECK_VALUE(x.size(2) == 5, "X.size(2) must equal 5");
    TORCH_CHECK_VALUE(n.dim() == 1, "N must be 1-D");
    TORCH_CHECK_VALUE(nn.dim() == 2, "NN must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm = static_cast<int>(x.size(0));
    const int max_size = static_cast<int>(x.size(1));

    TORCH_CHECK_VALUE(x.size(3) == max_size, "X shape must be (nm, max_size, 5, max_size)");
    TORCH_CHECK_VALUE(n.size(0) == nm, "N.size(0) must equal X.size(0)");
    TORCH_CHECK_VALUE(nn.size(0) == nm && nn.size(1) == max_size, "NN shape mismatch");

    auto K = torch::empty({nm, nm}, x.options());
    if (x.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_symm_cu(
            x.data_ptr<float>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            K.data_ptr<float>(),
            static_cast<float>(sigma),
            nm,
            max_size,
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_symm_cu(
            x.data_ptr<double>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            K.data_ptr<double>(),
            sigma,
            nm,
            max_size,
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K;
}

torch::Tensor kernel_gaussian_symm_rfp(
    torch::Tensor x, torch::Tensor n, torch::Tensor nn, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    check_cuda_floating(x, "X");
    check_cuda_int32(n, "N");
    check_cuda_int32(nn, "NN");

    TORCH_CHECK_VALUE(x.dim() == 4, "X must be 4-D");
    TORCH_CHECK_VALUE(x.size(2) == 5, "X.size(2) must equal 5");
    TORCH_CHECK_VALUE(n.dim() == 1, "N must be 1-D");
    TORCH_CHECK_VALUE(nn.dim() == 2, "NN must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm = static_cast<int>(x.size(0));
    const int max_size = static_cast<int>(x.size(1));
    const long long n_rfp = static_cast<long long>(nm) * (nm + 1) / 2;

    TORCH_CHECK_VALUE(x.size(3) == max_size, "X shape must be (nm, max_size, 5, max_size)");
    TORCH_CHECK_VALUE(n.size(0) == nm, "N.size(0) must equal X.size(0)");
    TORCH_CHECK_VALUE(nn.size(0) == nm && nn.size(1) == max_size, "NN shape mismatch");

    auto K_rfp = torch::empty({n_rfp}, x.options());
    if (x.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_symm_rfp_cu(
            x.data_ptr<float>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            K_rfp.data_ptr<float>(),
            static_cast<float>(sigma),
            nm,
            max_size,
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_symm_rfp_cu(
            x.data_ptr<double>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            K_rfp.data_ptr<double>(),
            sigma,
            nm,
            max_size,
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K_rfp;
}

torch::Tensor kernel_gaussian_jacobian(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1,
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    check_cuda_floating(x1, "X1");
    check_cuda_floating(x2, "X2");
    check_cuda_floating(coords1, "coords1");
    check_cuda_int32(n1, "N1");
    check_cuda_int32(n2, "N2");
    check_cuda_int32(nn1, "NN1");
    check_cuda_int32(nn2, "NN2");
    check_cuda_int32(z1, "Z1");

    TORCH_CHECK_VALUE(x1.scalar_type() == x2.scalar_type(), "X1 and X2 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == coords1.scalar_type(), "X1 and coords1 dtype must match");
    TORCH_CHECK_VALUE(x1.dim() == 4, "X1 must be 4-D");
    TORCH_CHECK_VALUE(x2.dim() == 4, "X2 must be 4-D");
    TORCH_CHECK_VALUE(x1.size(2) == 5, "X1.size(2) must equal 5");
    TORCH_CHECK_VALUE(x2.size(2) == 5, "X2.size(2) must equal 5");
    TORCH_CHECK_VALUE(n1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(n2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(nn1.dim() == 2, "NN1 must be 2-D");
    TORCH_CHECK_VALUE(nn2.dim() == 2, "NN2 must be 2-D");
    TORCH_CHECK_VALUE(coords1.dim() == 3, "coords1 must be 3-D");
    TORCH_CHECK_VALUE(z1.dim() == 2, "Z1 must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm1 = static_cast<int>(x1.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size2 = static_cast<int>(x2.size(1));

    TORCH_CHECK_VALUE(x1.size(3) == max_size1, "X1 shape must be (nm1, max_size1, 5, max_size1)");
    TORCH_CHECK_VALUE(x2.size(3) == max_size2, "X2 shape must be (nm2, max_size2, 5, max_size2)");
    TORCH_CHECK_VALUE(n1.size(0) == nm1, "N1.size(0) must equal X1.size(0)");
    TORCH_CHECK_VALUE(n2.size(0) == nm2, "N2.size(0) must equal X2.size(0)");
    TORCH_CHECK_VALUE(nn1.size(0) == nm1 && nn1.size(1) == max_size1, "NN1 shape mismatch");
    TORCH_CHECK_VALUE(nn2.size(0) == nm2 && nn2.size(1) == max_size2, "NN2 shape mismatch");
    TORCH_CHECK_VALUE(
        coords1.size(0) == nm1 && coords1.size(1) == max_size1 && coords1.size(2) == 3,
        "coords1 shape must be (nm1, max_size1, 3)"
    );
    TORCH_CHECK_VALUE(
        z1.size(0) == nm1 && z1.size(1) == max_size1,
        "Z1 shape must be (nm1, max_size1)"
    );

    const auto n1_host = n1.to(torch::kCPU);
    const int *n1_ptr = n1_host.data_ptr<int>();
    long long d_a_rows = 0;
    for (int a = 0; a < nm1; ++a) {
        TORCH_CHECK_VALUE(
            n1_ptr[a] >= 0 && n1_ptr[a] <= max_size1,
            "N1 entries must be in [0, max_size1]"
        );
        d_a_rows += 3LL * n1_ptr[a];
    }
    TORCH_CHECK_VALUE(d_a_rows > 0, "kernel_jacobian: query set has no atoms");

    auto J = torch::empty({d_a_rows, nm2}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_jacobian_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            J.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_jacobian_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            J.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return J;
}

torch::Tensor kernel_gaussian_jacobian_t(
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, torch::Tensor x1, torch::Tensor n1,
    torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x1, "X1");
    check_cuda_floating(x2, "X2");
    check_cuda_floating(coords1, "coords1");
    check_cuda_int32(n1, "N1");
    check_cuda_int32(n2, "N2");
    check_cuda_int32(nn1, "NN1");
    check_cuda_int32(nn2, "NN2");
    check_cuda_int32(z1, "Z1");

    TORCH_CHECK_VALUE(x1.scalar_type() == x2.scalar_type(), "X1 and X2 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == coords1.scalar_type(), "X1 and coords1 dtype must match");
    TORCH_CHECK_VALUE(x1.dim() == 4, "X1 must be 4-D");
    TORCH_CHECK_VALUE(x2.dim() == 4, "X2 must be 4-D");
    TORCH_CHECK_VALUE(x1.size(2) == 5, "X1.size(2) must equal 5");
    TORCH_CHECK_VALUE(x2.size(2) == 5, "X2.size(2) must equal 5");
    TORCH_CHECK_VALUE(n1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(n2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(nn1.dim() == 2, "NN1 must be 2-D");
    TORCH_CHECK_VALUE(nn2.dim() == 2, "NN2 must be 2-D");
    TORCH_CHECK_VALUE(coords1.dim() == 3, "coords1 must be 3-D");
    TORCH_CHECK_VALUE(z1.dim() == 2, "Z1 must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm1 = static_cast<int>(x1.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size2 = static_cast<int>(x2.size(1));

    TORCH_CHECK_VALUE(x1.size(3) == max_size1, "X1 shape must be (nm1, max_size1, 5, max_size1)");
    TORCH_CHECK_VALUE(x2.size(3) == max_size2, "X2 shape must be (nm2, max_size2, 5, max_size2)");
    TORCH_CHECK_VALUE(n1.size(0) == nm1, "N1.size(0) must equal X1.size(0)");
    TORCH_CHECK_VALUE(n2.size(0) == nm2, "N2.size(0) must equal X2.size(0)");
    TORCH_CHECK_VALUE(nn1.size(0) == nm1 && nn1.size(1) == max_size1, "NN1 shape mismatch");
    TORCH_CHECK_VALUE(nn2.size(0) == nm2 && nn2.size(1) == max_size2, "NN2 shape mismatch");
    TORCH_CHECK_VALUE(
        coords1.size(0) == nm1 && coords1.size(1) == max_size1 && coords1.size(2) == 3,
        "coords1 shape must be (nm1, max_size1, 3)"
    );
    TORCH_CHECK_VALUE(
        z1.size(0) == nm1 && z1.size(1) == max_size1,
        "Z1 shape must be (nm1, max_size1)"
    );

    const auto n1_host = n1.to(torch::kCPU);
    const int *n1_ptr = n1_host.data_ptr<int>();
    long long d_a_rows = 0;
    for (int a = 0; a < nm1; ++a) {
        TORCH_CHECK_VALUE(
            n1_ptr[a] >= 0 && n1_ptr[a] <= max_size1,
            "N1 entries must be in [0, max_size1]"
        );
        d_a_rows += 3LL * n1_ptr[a];
    }
    TORCH_CHECK_VALUE(d_a_rows > 0, "kernel_jacobian_t: query set has no atoms");

    auto Jt = torch::empty({nm2, d_a_rows}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_jacobian_t_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            Jt.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_jacobian_t_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            Jt.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return Jt;
}

torch::Tensor kernel_gaussian_hessian(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1,
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, torch::Tensor coords2, torch::Tensor z2,
    double sigma, double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x1, "X1");
    check_cuda_floating(x2, "X2");
    check_cuda_floating(coords1, "coords1");
    check_cuda_floating(coords2, "coords2");
    check_cuda_int32(n1, "N1");
    check_cuda_int32(n2, "N2");
    check_cuda_int32(nn1, "NN1");
    check_cuda_int32(nn2, "NN2");
    check_cuda_int32(z1, "Z1");
    check_cuda_int32(z2, "Z2");

    TORCH_CHECK_VALUE(x1.scalar_type() == x2.scalar_type(), "X1 and X2 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == coords1.scalar_type(), "X1 and coords1 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == coords2.scalar_type(), "X1 and coords2 dtype must match");
    TORCH_CHECK_VALUE(x1.dim() == 4, "X1 must be 4-D");
    TORCH_CHECK_VALUE(x2.dim() == 4, "X2 must be 4-D");
    TORCH_CHECK_VALUE(x1.size(2) == 5, "X1.size(2) must equal 5");
    TORCH_CHECK_VALUE(x2.size(2) == 5, "X2.size(2) must equal 5");
    TORCH_CHECK_VALUE(n1.dim() == 1, "N1 must be 1-D");
    TORCH_CHECK_VALUE(n2.dim() == 1, "N2 must be 1-D");
    TORCH_CHECK_VALUE(nn1.dim() == 2, "NN1 must be 2-D");
    TORCH_CHECK_VALUE(nn2.dim() == 2, "NN2 must be 2-D");
    TORCH_CHECK_VALUE(coords1.dim() == 3, "coords1 must be 3-D");
    TORCH_CHECK_VALUE(coords2.dim() == 3, "coords2 must be 3-D");
    TORCH_CHECK_VALUE(z1.dim() == 2, "Z1 must be 2-D");
    TORCH_CHECK_VALUE(z2.dim() == 2, "Z2 must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");
    TORCH_CHECK_VALUE(cut_distance > 0.0, "cut_distance must be positive");

    const int nm1 = static_cast<int>(x1.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size2 = static_cast<int>(x2.size(1));

    TORCH_CHECK_VALUE(x1.size(3) == max_size1, "X1 shape must be (nm1, max_size1, 5, max_size1)");
    TORCH_CHECK_VALUE(x2.size(3) == max_size2, "X2 shape must be (nm2, max_size2, 5, max_size2)");
    TORCH_CHECK_VALUE(n1.size(0) == nm1, "N1.size(0) must equal X1.size(0)");
    TORCH_CHECK_VALUE(n2.size(0) == nm2, "N2.size(0) must equal X2.size(0)");
    TORCH_CHECK_VALUE(nn1.size(0) == nm1 && nn1.size(1) == max_size1, "NN1 shape mismatch");
    TORCH_CHECK_VALUE(nn2.size(0) == nm2 && nn2.size(1) == max_size2, "NN2 shape mismatch");
    TORCH_CHECK_VALUE(
        coords1.size(0) == nm1 && coords1.size(1) == max_size1 && coords1.size(2) == 3,
        "coords1 shape must be (nm1, max_size1, 3)"
    );
    TORCH_CHECK_VALUE(
        coords2.size(0) == nm2 && coords2.size(1) == max_size2 && coords2.size(2) == 3,
        "coords2 shape must be (nm2, max_size2, 3)"
    );
    TORCH_CHECK_VALUE(
        z1.size(0) == nm1 && z1.size(1) == max_size1,
        "Z1 shape must be (nm1, max_size1)"
    );
    TORCH_CHECK_VALUE(
        z2.size(0) == nm2 && z2.size(1) == max_size2,
        "Z2 shape must be (nm2, max_size2)"
    );

    const auto n1_host = n1.to(torch::kCPU);
    const int *n1_ptr = n1_host.data_ptr<int>();
    long long d_a_rows = 0;
    for (int a = 0; a < nm1; ++a) {
        TORCH_CHECK_VALUE(
            n1_ptr[a] >= 0 && n1_ptr[a] <= max_size1,
            "N1 entries must be in [0, max_size1]"
        );
        d_a_rows += 3LL * n1_ptr[a];
    }
    const auto n2_host = n2.to(torch::kCPU);
    const int *n2_ptr = n2_host.data_ptr<int>();
    long long d_b_cols = 0;
    for (int b = 0; b < nm2; ++b) {
        TORCH_CHECK_VALUE(
            n2_ptr[b] >= 0 && n2_ptr[b] <= max_size2,
            "N2 entries must be in [0, max_size2]"
        );
        d_b_cols += 3LL * n2_ptr[b];
    }
    TORCH_CHECK_VALUE(d_a_rows > 0 && d_b_cols > 0, "kernel_hessian: empty molecule set");

    auto H = torch::empty({d_a_rows, d_b_cols}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_hessian_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<float>(),
            z2.data_ptr<int>(),
            H.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_hessian_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<double>(),
            z2.data_ptr<int>(),
            H.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return H;
}

torch::Tensor kernel_gaussian_full(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1,
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, torch::Tensor coords2, torch::Tensor z2,
    double sigma, double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x1, "X1");
    check_cuda_floating(x2, "X2");
    check_cuda_floating(coords1, "coords1");
    check_cuda_floating(coords2, "coords2");
    check_cuda_int32(n1, "N1");
    check_cuda_int32(n2, "N2");
    check_cuda_int32(nn1, "NN1");
    check_cuda_int32(nn2, "NN2");
    check_cuda_int32(z1, "Z1");
    check_cuda_int32(z2, "Z2");

    TORCH_CHECK_VALUE(x1.scalar_type() == x2.scalar_type(), "X1 and X2 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == coords1.scalar_type(), "X1 and coords1 dtype must match");
    TORCH_CHECK_VALUE(x1.scalar_type() == coords2.scalar_type(), "X1 and coords2 dtype must match");
    TORCH_CHECK_VALUE(x1.dim() == 4 && x2.dim() == 4, "X1/x2 must be 4-D");
    TORCH_CHECK_VALUE(x1.size(2) == 5 && x2.size(2) == 5, "X channel dim must be 5");
    TORCH_CHECK_VALUE(n1.dim() == 1 && n2.dim() == 1, "N must be 1-D");
    TORCH_CHECK_VALUE(nn1.dim() == 2 && nn2.dim() == 2, "NN must be 2-D");
    TORCH_CHECK_VALUE(coords1.dim() == 3 && coords2.dim() == 3, "coords must be 3-D");
    TORCH_CHECK_VALUE(z1.dim() == 2 && z2.dim() == 2, "Z must be 2-D");
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    const int nm1 = static_cast<int>(x1.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size2 = static_cast<int>(x2.size(1));
    TORCH_CHECK_VALUE(
        x1.size(3) == max_size1 && x2.size(3) == max_size2,
        "X trailing size mismatch"
    );
    TORCH_CHECK_VALUE(n1.size(0) == nm1 && n2.size(0) == nm2, "N size mismatch");
    TORCH_CHECK_VALUE(nn1.size(0) == nm1 && nn1.size(1) == max_size1, "NN1 shape mismatch");
    TORCH_CHECK_VALUE(nn2.size(0) == nm2 && nn2.size(1) == max_size2, "NN2 shape mismatch");
    TORCH_CHECK_VALUE(
        coords1.size(0) == nm1 && coords1.size(1) == max_size1 && coords1.size(2) == 3,
        "coords1 shape mismatch"
    );
    TORCH_CHECK_VALUE(
        coords2.size(0) == nm2 && coords2.size(1) == max_size2 && coords2.size(2) == 3,
        "coords2 shape mismatch"
    );
    TORCH_CHECK_VALUE(z1.size(0) == nm1 && z1.size(1) == max_size1, "Z1 shape mismatch");
    TORCH_CHECK_VALUE(z2.size(0) == nm2 && z2.size(1) == max_size2, "Z2 shape mismatch");

    const auto n1_host = n1.to(torch::kCPU);
    const auto n2_host = n2.to(torch::kCPU);
    const int *n1_ptr = n1_host.data_ptr<int>();
    const int *n2_ptr = n2_host.data_ptr<int>();
    long long d_a_rows = 0;
    long long d_b_cols = 0;
    for (int a = 0; a < nm1; ++a) {
        d_a_rows += 3LL * n1_ptr[a];
    }
    for (int b = 0; b < nm2; ++b) {
        d_b_cols += 3LL * n2_ptr[b];
    }
    TORCH_CHECK_VALUE(d_a_rows > 0 && d_b_cols > 0, "kernel_full: empty molecule set");

    auto K = torch::empty({nm1 + d_a_rows, nm2 + d_b_cols}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_full_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<float>(),
            z2.data_ptr<int>(),
            K.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_full_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<double>(),
            z2.data_ptr<int>(),
            K.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K;
}

static long long fchl18_sum_d(torch::Tensor n, int nm, int max_size) {
    const auto n_host = n.to(torch::kCPU);
    const int *n_ptr = n_host.data_ptr<int>();
    long long D = 0;
    for (int a = 0; a < nm; ++a) {
        TORCH_CHECK_VALUE(
            n_ptr[a] >= 0 && n_ptr[a] <= max_size,
            "N entries must be in [0, max_size]"
        );
        D += 3LL * n_ptr[a];
    }
    return D;
}

std::pair<torch::Tensor, torch::Tensor> kernel_gaussian_full_matvec(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1,
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, torch::Tensor coords2, torch::Tensor z2,
    torch::Tensor alpha_E, torch::Tensor alpha_F, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool compute_energy, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    const int nm1 = static_cast<int>(x1.size(0));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int max_size2 = static_cast<int>(x2.size(1));
    const long long d_a_rows = fchl18_sum_d(n1, nm1, max_size1);
    const long long d_b_cols = fchl18_sum_d(n2, nm2, max_size2);
    TORCH_CHECK_VALUE(d_a_rows > 0 && d_b_cols > 0, "kernel_full_matvec: empty molecule set");
    TORCH_CHECK_VALUE(
        alpha_E.dim() == 1 && alpha_E.size(0) == nm2,
        "alpha_E must have shape (N_B,)"
    );
    TORCH_CHECK_VALUE(
        alpha_F.dim() == 1 && alpha_F.size(0) == d_b_cols,
        "alpha_F must have shape (D_B,)"
    );

    auto E = torch::zeros({nm1}, x1.options());
    auto F = torch::zeros({d_a_rows}, x1.options());
    const bool fp32 = x1.scalar_type() == torch::kFloat32;

    // Fused matvec (alchemy-aware) whenever the train set is larger than the query set.
    if (nm2 > nm1) {
        if (fp32) {
            kf::cuda::fchl18::kernel_gaussian_full_matvec_fused_cu(
                x1.data_ptr<float>(),
                x2.data_ptr<float>(),
                n1.data_ptr<int>(),
                n2.data_ptr<int>(),
                nn1.data_ptr<int>(),
                nn2.data_ptr<int>(),
                coords1.data_ptr<float>(),
                z1.data_ptr<int>(),
                coords2.data_ptr<float>(),
                z2.data_ptr<int>(),
                alpha_E.data_ptr<float>(),
                alpha_F.data_ptr<float>(),
                E.data_ptr<float>(),
                F.data_ptr<float>(),
                static_cast<float>(sigma),
                nm1,
                nm2,
                max_size1,
                max_size2,
                static_cast<int>(d_a_rows),
                static_cast<int>(d_b_cols),
                static_cast<float>(two_body_scaling),
                static_cast<float>(two_body_width),
                static_cast<float>(two_body_power),
                static_cast<float>(three_body_scaling),
                static_cast<float>(three_body_width),
                static_cast<float>(three_body_power),
                static_cast<float>(cut_start),
                static_cast<float>(cut_distance),
                fourier_order,
                use_atm,
                use_alchemy,
                alchemy_period_width,
                alchemy_group_width,
                compute_energy
            );
        } else {
            kf::cuda::fchl18::kernel_gaussian_full_matvec_fused_cu(
                x1.data_ptr<double>(),
                x2.data_ptr<double>(),
                n1.data_ptr<int>(),
                n2.data_ptr<int>(),
                nn1.data_ptr<int>(),
                nn2.data_ptr<int>(),
                coords1.data_ptr<double>(),
                z1.data_ptr<int>(),
                coords2.data_ptr<double>(),
                z2.data_ptr<int>(),
                alpha_E.data_ptr<double>(),
                alpha_F.data_ptr<double>(),
                E.data_ptr<double>(),
                F.data_ptr<double>(),
                sigma,
                nm1,
                nm2,
                max_size1,
                max_size2,
                static_cast<int>(d_a_rows),
                static_cast<int>(d_b_cols),
                two_body_scaling,
                two_body_width,
                two_body_power,
                three_body_scaling,
                three_body_width,
                three_body_power,
                cut_start,
                cut_distance,
                fourier_order,
                use_atm,
                use_alchemy,
                alchemy_period_width,
                alchemy_group_width,
                compute_energy
            );
        }
        return {E, F};
    }

    if (compute_energy) {
        if (fp32) {
            kf::cuda::fchl18::kernel_gaussian_jacobian_t_matvec_cu(
                x2.data_ptr<float>(),
                x1.data_ptr<float>(),
                n2.data_ptr<int>(),
                n1.data_ptr<int>(),
                nn2.data_ptr<int>(),
                nn1.data_ptr<int>(),
                coords2.data_ptr<float>(),
                z2.data_ptr<int>(),
                alpha_F.data_ptr<float>(),
                E.data_ptr<float>(),
                static_cast<float>(sigma),
                nm2,
                nm1,
                max_size2,
                max_size1,
                static_cast<int>(d_b_cols),
                static_cast<float>(two_body_scaling),
                static_cast<float>(two_body_width),
                static_cast<float>(two_body_power),
                static_cast<float>(three_body_scaling),
                static_cast<float>(three_body_width),
                static_cast<float>(three_body_power),
                static_cast<float>(cut_start),
                static_cast<float>(cut_distance),
                fourier_order,
                use_atm,
                use_alchemy,
                alchemy_period_width,
                alchemy_group_width
            );
        } else {
            kf::cuda::fchl18::kernel_gaussian_jacobian_t_matvec_cu(
                x2.data_ptr<double>(),
                x1.data_ptr<double>(),
                n2.data_ptr<int>(),
                n1.data_ptr<int>(),
                nn2.data_ptr<int>(),
                nn1.data_ptr<int>(),
                coords2.data_ptr<double>(),
                z2.data_ptr<int>(),
                alpha_F.data_ptr<double>(),
                E.data_ptr<double>(),
                sigma,
                nm2,
                nm1,
                max_size2,
                max_size1,
                static_cast<int>(d_b_cols),
                two_body_scaling,
                two_body_width,
                two_body_power,
                three_body_scaling,
                three_body_width,
                three_body_power,
                cut_start,
                cut_distance,
                fourier_order,
                use_atm,
                use_alchemy,
                alchemy_period_width,
                alchemy_group_width
            );
        }
    }

    if (fp32) {
        kf::cuda::fchl18::kernel_gaussian_jacobian_matvec_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            alpha_E.data_ptr<float>(),
            F.data_ptr<float>(),
            compute_energy ? E.data_ptr<float>() : nullptr,
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
        kf::cuda::fchl18::kernel_gaussian_hessian_matvec_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<float>(),
            z2.data_ptr<int>(),
            alpha_F.data_ptr<float>(),
            F.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_jacobian_matvec_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            alpha_E.data_ptr<double>(),
            F.data_ptr<double>(),
            compute_energy ? E.data_ptr<double>() : nullptr,
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
        kf::cuda::fchl18::kernel_gaussian_hessian_matvec_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<double>(),
            z2.data_ptr<int>(),
            alpha_F.data_ptr<double>(),
            F.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }

    return {E, F};
}

torch::Tensor kernel_gaussian_hessian_matvec(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1,
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, torch::Tensor coords2, torch::Tensor z2,
    torch::Tensor alpha_F, double sigma, double two_body_scaling, double two_body_width,
    double two_body_power, double three_body_scaling, double three_body_width,
    double three_body_power, double cut_start, double cut_distance, int fourier_order, bool use_atm,
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    const int nm1 = static_cast<int>(x1.size(0));
    const int nm2 = static_cast<int>(x2.size(0));
    const int max_size1 = static_cast<int>(x1.size(1));
    const int max_size2 = static_cast<int>(x2.size(1));
    const long long d_a_rows = fchl18_sum_d(n1, nm1, max_size1);
    const long long d_b_cols = fchl18_sum_d(n2, nm2, max_size2);
    TORCH_CHECK_VALUE(d_a_rows > 0 && d_b_cols > 0, "kernel_hessian_matvec: empty molecule set");
    TORCH_CHECK_VALUE(
        alpha_F.dim() == 1 && alpha_F.size(0) == d_b_cols,
        "alpha_F must have shape (D_B,)"
    );

    auto F = torch::zeros({d_a_rows}, x1.options());
    if (x1.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_hessian_matvec_cu(
            x1.data_ptr<float>(),
            x2.data_ptr<float>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<float>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<float>(),
            z2.data_ptr<int>(),
            alpha_F.data_ptr<float>(),
            F.data_ptr<float>(),
            static_cast<float>(sigma),
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_hessian_matvec_cu(
            x1.data_ptr<double>(),
            x2.data_ptr<double>(),
            n1.data_ptr<int>(),
            n2.data_ptr<int>(),
            nn1.data_ptr<int>(),
            nn2.data_ptr<int>(),
            coords1.data_ptr<double>(),
            z1.data_ptr<int>(),
            coords2.data_ptr<double>(),
            z2.data_ptr<int>(),
            alpha_F.data_ptr<double>(),
            F.data_ptr<double>(),
            sigma,
            nm1,
            nm2,
            max_size1,
            max_size2,
            static_cast<int>(d_a_rows),
            static_cast<int>(d_b_cols),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return F;
}

torch::Tensor kernel_gaussian_jacobian_t_matvec(
    torch::Tensor x_test, torch::Tensor n_test, torch::Tensor nn_test, torch::Tensor x_train,
    torch::Tensor n_train, torch::Tensor nn_train, torch::Tensor coords_train,
    torch::Tensor z_train, torch::Tensor alpha_F, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    const int nm_train = static_cast<int>(x_train.size(0));
    const int nm_test = static_cast<int>(x_test.size(0));
    const int max_train = static_cast<int>(x_train.size(1));
    const int max_test = static_cast<int>(x_test.size(1));
    const long long d_train = fchl18_sum_d(n_train, nm_train, max_train);
    TORCH_CHECK_VALUE(d_train > 0, "kernel_jacobian_t_matvec: empty molecule set");
    TORCH_CHECK_VALUE(
        alpha_F.dim() == 1 && alpha_F.size(0) == d_train,
        "alpha_F must have shape (D_train,)"
    );

    auto E = torch::zeros({nm_test}, x_test.options());
    if (x_train.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_jacobian_t_matvec_cu(
            x_train.data_ptr<float>(),
            x_test.data_ptr<float>(),
            n_train.data_ptr<int>(),
            n_test.data_ptr<int>(),
            nn_train.data_ptr<int>(),
            nn_test.data_ptr<int>(),
            coords_train.data_ptr<float>(),
            z_train.data_ptr<int>(),
            alpha_F.data_ptr<float>(),
            E.data_ptr<float>(),
            static_cast<float>(sigma),
            nm_train,
            nm_test,
            max_train,
            max_test,
            static_cast<int>(d_train),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_jacobian_t_matvec_cu(
            x_train.data_ptr<double>(),
            x_test.data_ptr<double>(),
            n_train.data_ptr<int>(),
            n_test.data_ptr<int>(),
            nn_train.data_ptr<int>(),
            nn_test.data_ptr<int>(),
            coords_train.data_ptr<double>(),
            z_train.data_ptr<int>(),
            alpha_F.data_ptr<double>(),
            E.data_ptr<double>(),
            sigma,
            nm_train,
            nm_test,
            max_train,
            max_test,
            static_cast<int>(d_train),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return E;
}

torch::Tensor kernel_gaussian_full_symm(
    torch::Tensor x, torch::Tensor n, torch::Tensor nn, torch::Tensor coords, torch::Tensor z,
    double sigma, double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x, "X");
    check_cuda_floating(coords, "coords");
    check_cuda_int32(n, "N");
    check_cuda_int32(nn, "NN");
    check_cuda_int32(z, "Z");
    TORCH_CHECK_VALUE(x.scalar_type() == coords.scalar_type(), "X and coords dtype must match");
    TORCH_CHECK_VALUE(x.dim() == 4 && x.size(2) == 5, "X must be (nm, max_size, 5, max_size)");
    TORCH_CHECK_VALUE(
        n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2,
        "invalid input: expected n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2"
    );
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    const int nm = static_cast<int>(x.size(0));
    const int max_size = static_cast<int>(x.size(1));
    TORCH_CHECK_VALUE(x.size(3) == max_size, "X trailing size mismatch");
    TORCH_CHECK_VALUE(n.size(0) == nm, "N size mismatch");
    TORCH_CHECK_VALUE(nn.size(0) == nm && nn.size(1) == max_size, "NN shape mismatch");
    TORCH_CHECK_VALUE(
        coords.size(0) == nm && coords.size(1) == max_size && coords.size(2) == 3,
        "coords shape mismatch"
    );
    TORCH_CHECK_VALUE(z.size(0) == nm && z.size(1) == max_size, "Z shape mismatch");

    const auto n_host = n.to(torch::kCPU);
    const int *n_ptr = n_host.data_ptr<int>();
    long long D = 0;
    for (int a = 0; a < nm; ++a) {
        D += 3LL * n_ptr[a];
    }
    TORCH_CHECK_VALUE(D > 0, "kernel_full_symm: empty molecule set");

    auto K = torch::empty({nm + D, nm + D}, x.options());
    if (x.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_full_symm_cu(
            x.data_ptr<float>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<float>(),
            z.data_ptr<int>(),
            K.data_ptr<float>(),
            static_cast<float>(sigma),
            nm,
            max_size,
            static_cast<int>(D),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_full_symm_cu(
            x.data_ptr<double>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<double>(),
            z.data_ptr<int>(),
            K.data_ptr<double>(),
            sigma,
            nm,
            max_size,
            static_cast<int>(D),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K;
}

torch::Tensor kernel_gaussian_full_symm_rfp(
    torch::Tensor x, torch::Tensor n, torch::Tensor nn, torch::Tensor coords, torch::Tensor z,
    double sigma, double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x, "X");
    check_cuda_floating(coords, "coords");
    check_cuda_int32(n, "N");
    check_cuda_int32(nn, "NN");
    check_cuda_int32(z, "Z");
    TORCH_CHECK_VALUE(x.scalar_type() == coords.scalar_type(), "X and coords dtype must match");
    TORCH_CHECK_VALUE(x.dim() == 4 && x.size(2) == 5, "X must be (nm, max_size, 5, max_size)");
    TORCH_CHECK_VALUE(
        n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2,
        "invalid input: expected n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2"
    );
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    const int nm = static_cast<int>(x.size(0));
    const int max_size = static_cast<int>(x.size(1));
    TORCH_CHECK_VALUE(x.size(3) == max_size, "X trailing size mismatch");
    TORCH_CHECK_VALUE(n.size(0) == nm, "N size mismatch");
    TORCH_CHECK_VALUE(nn.size(0) == nm && nn.size(1) == max_size, "NN shape mismatch");
    TORCH_CHECK_VALUE(
        coords.size(0) == nm && coords.size(1) == max_size && coords.size(2) == 3,
        "coords shape mismatch"
    );
    TORCH_CHECK_VALUE(z.size(0) == nm && z.size(1) == max_size, "Z shape mismatch");

    const auto n_host = n.to(torch::kCPU);
    const int *n_ptr = n_host.data_ptr<int>();
    long long D = 0;
    for (int a = 0; a < nm; ++a) {
        D += 3LL * n_ptr[a];
    }
    TORCH_CHECK_VALUE(D > 0, "kernel_full_symm_rfp: empty molecule set");

    const long long BIG = nm + D;
    const long long rfp_len = BIG * (BIG + 1) / 2;
    auto K_rfp = torch::empty({rfp_len}, x.options());
    if (x.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_full_symm_rfp_cu(
            x.data_ptr<float>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<float>(),
            z.data_ptr<int>(),
            K_rfp.data_ptr<float>(),
            static_cast<float>(sigma),
            nm,
            max_size,
            static_cast<int>(D),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_full_symm_rfp_cu(
            x.data_ptr<double>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<double>(),
            z.data_ptr<int>(),
            K_rfp.data_ptr<double>(),
            sigma,
            nm,
            max_size,
            static_cast<int>(D),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K_rfp;
}

torch::Tensor kernel_gaussian_gradient(
    torch::Tensor x1, torch::Tensor n1, torch::Tensor nn1, torch::Tensor coords1, torch::Tensor z1,
    torch::Tensor x2, torch::Tensor n2, torch::Tensor nn2, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    // Single-query convenience wrapper around jacobian with CPU gradient layout
    // G[alpha, mu, b] = dK[A,b]/dR_A[alpha, mu].
    TORCH_CHECK_VALUE(x1.dim() == 4 && x1.size(0) == 1, "kernel_gradient requires nm1 == 1");
    check_cuda_int32(n1, "N1");
    const auto n1_host = n1.to(torch::kCPU);
    TORCH_CHECK_VALUE(n1_host.numel() == 1, "N1 must have length 1");
    const int n_atoms = n1_host.data_ptr<int>()[0];
    TORCH_CHECK_VALUE(n_atoms > 0, "kernel_gradient: empty query molecule");

    auto J = kernel_gaussian_jacobian(
        x1,
        n1,
        nn1,
        coords1,
        z1,
        x2,
        n2,
        nn2,
        sigma,
        two_body_scaling,
        two_body_width,
        two_body_power,
        three_body_scaling,
        three_body_width,
        three_body_power,
        cut_start,
        cut_distance,
        fourier_order,
        use_atm,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );
    // J is (3*n_atoms, nm2) with row = alpha*3 + mu → (n_atoms, 3, nm2).
    return J.view({n_atoms, 3, J.size(1)});
}

torch::Tensor kernel_gaussian_hessian_symm(
    torch::Tensor x, torch::Tensor n, torch::Tensor nn, torch::Tensor coords, torch::Tensor z,
    double sigma, double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x, "X");
    check_cuda_floating(coords, "coords");
    check_cuda_int32(n, "N");
    check_cuda_int32(nn, "NN");
    check_cuda_int32(z, "Z");
    TORCH_CHECK_VALUE(x.scalar_type() == coords.scalar_type(), "X and coords dtype must match");
    TORCH_CHECK_VALUE(x.dim() == 4 && x.size(2) == 5, "X must be (nm, max_size, 5, max_size)");
    TORCH_CHECK_VALUE(
        n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2,
        "invalid input: expected n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2"
    );
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    const int nm = static_cast<int>(x.size(0));
    const int max_size = static_cast<int>(x.size(1));
    TORCH_CHECK_VALUE(x.size(3) == max_size, "X trailing size mismatch");
    TORCH_CHECK_VALUE(n.size(0) == nm, "N size mismatch");
    TORCH_CHECK_VALUE(nn.size(0) == nm && nn.size(1) == max_size, "NN shape mismatch");
    TORCH_CHECK_VALUE(
        coords.size(0) == nm && coords.size(1) == max_size && coords.size(2) == 3,
        "coords shape mismatch"
    );
    TORCH_CHECK_VALUE(z.size(0) == nm && z.size(1) == max_size, "Z shape mismatch");

    const auto n_host = n.to(torch::kCPU);
    const int *n_ptr = n_host.data_ptr<int>();
    long long D = 0;
    for (int a = 0; a < nm; ++a) {
        D += 3LL * n_ptr[a];
    }
    TORCH_CHECK_VALUE(D > 0, "kernel_hessian_symm: empty molecule set");

    auto H = torch::empty({D, D}, x.options());
    if (x.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_hessian_symm_cu(
            x.data_ptr<float>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<float>(),
            z.data_ptr<int>(),
            H.data_ptr<float>(),
            static_cast<float>(sigma),
            nm,
            max_size,
            static_cast<int>(D),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_hessian_symm_cu(
            x.data_ptr<double>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<double>(),
            z.data_ptr<int>(),
            H.data_ptr<double>(),
            sigma,
            nm,
            max_size,
            static_cast<int>(D),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return H;
}

torch::Tensor kernel_gaussian_hessian_symm_rfp(
    torch::Tensor x, torch::Tensor n, torch::Tensor nn, torch::Tensor coords, torch::Tensor z,
    double sigma, double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    check_cuda_floating(x, "X");
    check_cuda_floating(coords, "coords");
    check_cuda_int32(n, "N");
    check_cuda_int32(nn, "NN");
    check_cuda_int32(z, "Z");
    TORCH_CHECK_VALUE(x.scalar_type() == coords.scalar_type(), "X and coords dtype must match");
    TORCH_CHECK_VALUE(x.dim() == 4 && x.size(2) == 5, "X must be (nm, max_size, 5, max_size)");
    TORCH_CHECK_VALUE(
        n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2,
        "invalid input: expected n.dim() == 1 && nn.dim() == 2 && coords.dim() == 3 && z.dim() == 2"
    );
    TORCH_CHECK_VALUE(sigma > 0.0, "sigma must be positive");

    const int nm = static_cast<int>(x.size(0));
    const int max_size = static_cast<int>(x.size(1));
    TORCH_CHECK_VALUE(x.size(3) == max_size, "X trailing size mismatch");
    TORCH_CHECK_VALUE(n.size(0) == nm, "N size mismatch");
    TORCH_CHECK_VALUE(nn.size(0) == nm && nn.size(1) == max_size, "NN shape mismatch");
    TORCH_CHECK_VALUE(
        coords.size(0) == nm && coords.size(1) == max_size && coords.size(2) == 3,
        "coords shape mismatch"
    );
    TORCH_CHECK_VALUE(z.size(0) == nm && z.size(1) == max_size, "Z shape mismatch");

    const auto n_host = n.to(torch::kCPU);
    const int *n_ptr = n_host.data_ptr<int>();
    long long D = 0;
    for (int a = 0; a < nm; ++a) {
        D += 3LL * n_ptr[a];
    }
    TORCH_CHECK_VALUE(D > 0, "kernel_hessian_symm_rfp: empty molecule set");

    const long long rfp_len = D * (D + 1) / 2;
    auto H_rfp = torch::empty({rfp_len}, x.options());
    if (x.scalar_type() == torch::kFloat32) {
        kf::cuda::fchl18::kernel_gaussian_hessian_symm_rfp_cu(
            x.data_ptr<float>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<float>(),
            z.data_ptr<int>(),
            H_rfp.data_ptr<float>(),
            static_cast<float>(sigma),
            nm,
            max_size,
            static_cast<int>(D),
            static_cast<float>(two_body_scaling),
            static_cast<float>(two_body_width),
            static_cast<float>(two_body_power),
            static_cast<float>(three_body_scaling),
            static_cast<float>(three_body_width),
            static_cast<float>(three_body_power),
            static_cast<float>(cut_start),
            static_cast<float>(cut_distance),
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    } else {
        kf::cuda::fchl18::kernel_gaussian_hessian_symm_rfp_cu(
            x.data_ptr<double>(),
            n.data_ptr<int>(),
            nn.data_ptr<int>(),
            coords.data_ptr<double>(),
            z.data_ptr<int>(),
            H_rfp.data_ptr<double>(),
            sigma,
            nm,
            max_size,
            static_cast<int>(D),
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return H_rfp;
}

}  // namespace

PYBIND11_MODULE(cuda_fchl18_kernel, m) {
    m.doc() = "CUDA FCHL18 kernels (private; use kernelforge.cuda.kernels.fchl18).";
    m.attr("__torch_build_version__") = KF_TORCH_BUILD_VERSION;

    m.def(
        "_set_three_body_weight_mode",
        kf::cuda::bindings::entry([](int mode) {
            kf::cuda::fchl18::set_fchl18_three_body_weight_mode(mode);
        }),
        py::arg("mode"),
        R"doc(
Set the host-side FCHL18 three-body radial weight mode.

Modes
-----
0 : product power ``(r_ij * r_ik * r_jk)^(-p)`` (legacy / qml)
1 : bond-normalized product ``(r'_ij * r'_ik * r'_jk)^(-p)`` with ``r' = r / r0``
2 : bond-normalized exp-sum ``exp(-α * (r'_ij + r'_ik + r'_jk))``
    (``three_body_power`` is used as α)

Applies to subsequent CUDA FCHL18 kernel / Jacobian / Hessian / full calls.
)doc",
        py::call_guard<py::gil_scoped_release>()
    );
    m.def(
        "_get_three_body_weight_mode",
        kf::cuda::bindings::entry([]() {
            return kf::cuda::fchl18::get_fchl18_three_body_weight_mode();
        }),
        R"doc(Return the current three-body radial weight mode (0, 1, or 2).)doc",
        py::call_guard<py::gil_scoped_release>()
    );

    m.def(
        "kernel",
        kf::cuda::bindings::entry(&kernel_gaussian),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
FCHL18 kernel between two sets.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K : torch.Tensor, shape (n1, n2)
)pbdoc"
    );

    m.def(
        "kernel_matvec",
        kf::cuda::bindings::entry(&kernel_gaussian_matvec),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("alpha"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Energies ``K(set1, set2) @ alpha`` without forming the kernel.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
alpha : torch.Tensor, shape (n2,)
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
E : torch.Tensor, shape (n1,)
)pbdoc"
    );

    m.def(
        "kernel_symm",
        kf::cuda::bindings::entry(&kernel_gaussian_symm),
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric FCHL18 kernel of one set.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X, N, NN : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K : torch.Tensor, shape (n, n)
)pbdoc"
    );

    m.def(
        "kernel_symm_rfp",
        kf::cuda::bindings::entry(&kernel_gaussian_symm_rfp),
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric FCHL18 kernel in RFP storage (TRANSR='N', UPLO='U').

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X, N, NN : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K_rfp : torch.Tensor, shape (n (n + 1) / 2,)
)pbdoc"
    );

    m.def(
        "kernel_jacobian",
        kf::cuda::bindings::entry(&kernel_gaussian_jacobian),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("R1"),
        py::arg("Z1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Kernel derivative with respect to the coordinates of set 1.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R1 : torch.Tensor, shape (n1, max_size1, 3)
Z1 : torch.Tensor, shape (n1, max_size1), int32
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K : torch.Tensor, shape (3 sum(N1), n2)
)pbdoc"
    );

    m.def(
        "kernel_jacobian_t",
        kf::cuda::bindings::entry(&kernel_gaussian_jacobian_t),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("R2"),
        py::arg("Z2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Kernel derivative with respect to the coordinates of set 2.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R2 : torch.Tensor, shape (n2, max_size2, 3)
Z2 : torch.Tensor, shape (n2, max_size2), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K : torch.Tensor, shape (n1, 3 sum(N2))
)pbdoc"
    );

    m.def(
        "kernel_gradient",
        kf::cuda::bindings::entry(&kernel_gaussian_gradient),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("R1"),
        py::arg("Z1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Gradient for ONE query molecule (n1 == 1) against a set.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R1 : torch.Tensor, shape (n1, max_size1, 3)
Z1 : torch.Tensor, shape (n1, max_size1), int32
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
G : torch.Tensor, shape (n_atoms, 3, n2)
)pbdoc"
    );

    m.def(
        "kernel_hessian",
        kf::cuda::bindings::entry(&kernel_gaussian_hessian),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("R1"),
        py::arg("Z1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("R2"),
        py::arg("Z2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Force-force FCHL18 kernel between two sets.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R1 : torch.Tensor, shape (n1, max_size1, 3)
Z1 : torch.Tensor, shape (n1, max_size1), int32
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R2 : torch.Tensor, shape (n2, max_size2, 3)
Z2 : torch.Tensor, shape (n2, max_size2), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
H : torch.Tensor, shape (3 sum(N1), 3 sum(N2))
)pbdoc"
    );

    m.def(
        "kernel_hessian_symm",
        kf::cuda::bindings::entry(&kernel_gaussian_hessian_symm),
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::arg("R"),
        py::arg("Z"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric force-force FCHL18 kernel.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X, N, NN : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R : torch.Tensor, shape (n, max_size, 3)
Z : torch.Tensor, shape (n, max_size), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
H : torch.Tensor, shape (D, D), D = 3 sum(N)
)pbdoc"
    );

    m.def(
        "kernel_hessian_symm_rfp",
        kf::cuda::bindings::entry(&kernel_gaussian_hessian_symm_rfp),
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::arg("R"),
        py::arg("Z"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric force-force FCHL18 kernel in RFP storage.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X, N, NN : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R : torch.Tensor, shape (n, max_size, 3)
Z : torch.Tensor, shape (n, max_size), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
H_rfp : torch.Tensor, shape (D (D + 1) / 2,)
)pbdoc"
    );

    m.def(
        "kernel_full",
        kf::cuda::bindings::entry(&kernel_gaussian_full),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("R1"),
        py::arg("Z1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("R2"),
        py::arg("Z2"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Combined energy + force FCHL18 kernel ``[[K, J_t], [J, H]]``.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R1 : torch.Tensor, shape (n1, max_size1, 3)
Z1 : torch.Tensor, shape (n1, max_size1), int32
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R2 : torch.Tensor, shape (n2, max_size2, 3)
Z2 : torch.Tensor, shape (n2, max_size2), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K : torch.Tensor, shape (n1 + 3 sum(N1), n2 + 3 sum(N2))
)pbdoc"
    );

    m.def(
        "kernel_full_symm",
        kf::cuda::bindings::entry(&kernel_gaussian_full_symm),
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::arg("R"),
        py::arg("Z"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric combined energy + force FCHL18 kernel.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X, N, NN : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R : torch.Tensor, shape (n, max_size, 3)
Z : torch.Tensor, shape (n, max_size), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K : torch.Tensor
)pbdoc"
    );

    m.def(
        "kernel_full_symm_rfp",
        kf::cuda::bindings::entry(&kernel_gaussian_full_symm_rfp),
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::arg("R"),
        py::arg("Z"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Symmetric combined energy + force FCHL18 kernel in RFP storage.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X, N, NN : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R : torch.Tensor, shape (n, max_size, 3)
Z : torch.Tensor, shape (n, max_size), int32
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
K_rfp : torch.Tensor
)pbdoc"
    );

    m.def(
        "kernel_full_matvec",
        kf::cuda::bindings::entry(&kernel_gaussian_full_matvec),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("R1"),
        py::arg("Z1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("R2"),
        py::arg("Z2"),
        py::arg("alpha_E"),
        py::arg("alpha_F"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("compute_energy") = true,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Energies and forces from the combined kernel without forming it.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R1 : torch.Tensor, shape (n1, max_size1, 3)
Z1 : torch.Tensor, shape (n1, max_size1), int32
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R2 : torch.Tensor, shape (n2, max_size2, 3)
Z2 : torch.Tensor, shape (n2, max_size2), int32
alpha_E : torch.Tensor, shape (n2,)
alpha_F : torch.Tensor, shape (3 sum(N2),)
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
E : torch.Tensor, shape (n1,)
F : torch.Tensor, shape (3 sum(N1),)
)pbdoc"
    );

    m.def(
        "kernel_hessian_matvec",
        kf::cuda::bindings::entry(&kernel_gaussian_hessian_matvec),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("R1"),
        py::arg("Z1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("R2"),
        py::arg("Z2"),
        py::arg("alpha_F"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Forces ``H(set1, set2) @ alpha_F`` without forming the Hessian kernel.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R1 : torch.Tensor, shape (n1, max_size1, 3)
Z1 : torch.Tensor, shape (n1, max_size1), int32
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R2 : torch.Tensor, shape (n2, max_size2, 3)
Z2 : torch.Tensor, shape (n2, max_size2), int32
alpha_F : torch.Tensor, shape (3 sum(N2),)
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
F : torch.Tensor, shape (3 sum(N1),)
)pbdoc"
    );

    m.def(
        "kernel_jacobian_t_matvec",
        kf::cuda::bindings::entry(&kernel_gaussian_jacobian_t_matvec),
        py::arg("X1"),
        py::arg("N1"),
        py::arg("NN1"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("R2"),
        py::arg("Z2"),
        py::arg("alpha_F"),
        py::kw_only(),
        py::arg("sigma"),
        py::arg("two_body_scaling") = kf::fchl18::kDefaultParams.two_body_scaling,
        py::arg("two_body_width") = kf::fchl18::kDefaultParams.two_body_width,
        py::arg("two_body_power") = kf::fchl18::kDefaultParams.two_body_power,
        py::arg("three_body_scaling") = kf::fchl18::kDefaultParams.three_body_scaling,
        py::arg("three_body_width") = kf::fchl18::kDefaultParams.three_body_width,
        py::arg("three_body_power") = kf::fchl18::kDefaultParams.three_body_power,
        py::arg("cut_start") = kf::fchl18::kDefaultParams.cut_start,
        py::arg("cut_distance") = kf::fchl18::kDefaultParams.cut_distance,
        py::arg("fourier_order") = kf::fchl18::kDefaultParams.fourier_order,
        py::arg("use_atm") = kf::fchl18::kDefaultParams.use_atm,
        py::arg("use_alchemy") = kf::fchl18::kDefaultParams.use_alchemy,
        py::arg("alchemy_period_width") = kf::fchl18::kDefaultParams.alchemy_period_width,
        py::arg("alchemy_group_width") = kf::fchl18::kDefaultParams.alchemy_group_width,
        py::call_guard<py::gil_scoped_release>(),
        R"pbdoc(
Energies ``J_t(set1, set2) @ alpha_F`` without forming the Jacobian kernel.

All tensors on one CUDA device; float32 or float64 (one dtype throughout).

Parameters
----------
X1, N1, NN1 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
X2, N2, NN2 : torch.Tensor
    Representations from ``kernelforge.cuda.representations.fchl18.generate``.
R2 : torch.Tensor, shape (n2, max_size2, 3)
Z2 : torch.Tensor, shape (n2, max_size2), int32
alpha_F : torch.Tensor, shape (3 sum(N2),)
sigma, two_body_*, three_body_*, cut_start, cut_distance, fourier_order, use_atm,
use_alchemy, alchemy_period_width, alchemy_group_width
    As in kernelforge.kernels.fchl18 (same defaults).

Returns
-------
E : torch.Tensor, shape (n1,)
)pbdoc"
    );
}
