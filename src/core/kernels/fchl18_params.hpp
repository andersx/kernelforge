#pragma once
// The single table of FCHL18 kernel hyperparameter defaults, shared by the CPU and
// CUDA bindings and mirrored by kernelforge.models (FCHL18_DEFAULT_PARAMS).
// Values follow qmllib's FCHL defaults; force/energy-and-force kernels need
// cut_start >= 1.0, so 1.0 is the default for every kernel.

namespace kf::fchl18 {

struct Params {
    double two_body_scaling = 2.8284271247461903;  // sqrt(8)
    double two_body_width = 0.2;
    double two_body_power = 4.0;
    double three_body_scaling = 1.6;
    double three_body_width = 3.141592653589793;  // pi
    double three_body_power = 2.0;
    double cut_start = 1.0;
    double cut_distance = 5.0;
    int fourier_order = 1;
    bool use_atm = true;
    bool use_alchemy = false;
    double alchemy_period_width = 1.6;
    double alchemy_group_width = 1.6;
};

inline constexpr Params kDefaultParams{};

}  // namespace kf::fchl18
