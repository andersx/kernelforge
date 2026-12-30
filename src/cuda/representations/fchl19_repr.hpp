#pragma once

#include <tuple>

// Third-party
#include <torch/extension.h>

namespace kf::cuda {
namespace fchl19 {

// GPU FCHL19 forward representation and coordinate Jacobians (FP32 or FP64,
// dispatched automatically on coords.scalar_type()).
//
// coords                 : (nm, max_atoms, 3)  float32 or float64, CUDA
// Q                      : (nm, max_atoms)     int32, CUDA — element indices [0..nelements)
// N                      : (nm,)               int32, CUDA — active atom counts
// nelements              : number of distinct element types
// nRs2 / nRs3 / nFourier : basis-set sizes
// eta2, eta3, zeta       : Gaussian width / angular width parameters
// rcut, acut             : two-body / three-body cutoff radii
// two_body_decay         : power-law decay for 2-body prefactor
// three_body_decay       : power-law decay for 3-body ATM denominator
// three_body_weight_norm : pre-normalised three-body weight = sqrt(eta3/pi) * user_weight
//
// Returns                : (nm, max_atoms, rep_size) in coords.scalar_type(), CUDA
//   Padded atom slots (i >= N[m]) are zeroed.

torch::Tensor generate(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic = false
);

std::tuple<torch::Tensor, torch::Tensor> generate_with_gradients(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic = false
);

std::tuple<torch::Tensor, torch::Tensor> generate_with_gradients_md_single(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic = false
);

}  // namespace fchl19
}  // namespace kf::cuda
