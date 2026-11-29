#pragma once

#include <torch/extension.h>

namespace kf::cuda::rff {

torch::Tensor features(const torch::Tensor &X, const torch::Tensor &W, const torch::Tensor &b);

std::tuple<torch::Tensor, torch::Tensor> gramian_rfp(
    const torch::Tensor &X, const torch::Tensor &W, const torch::Tensor &b, const torch::Tensor &Y,
    int chunk_size
);

std::tuple<torch::Tensor, torch::Tensor> full_gramian_rfp(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &W, const torch::Tensor &b,
    const torch::Tensor &Y, const torch::Tensor &F, int energy_chunk, int gradient_chunk
);

torch::Tensor predict_energy(
    const torch::Tensor &X, const torch::Tensor &W, const torch::Tensor &b,
    const torch::Tensor &weights, int chunk_size
);

torch::Tensor predict_force(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &W, const torch::Tensor &b,
    const torch::Tensor &weights, int chunk_size
);

torch::Tensor features_elemental(
    const torch::Tensor &X, const torch::Tensor &Q, const torch::Tensor &N, const torch::Tensor &W,
    const torch::Tensor &b
);

torch::Tensor gradient_elemental(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &Q, const torch::Tensor &N,
    const torch::Tensor &W, const torch::Tensor &b, int chunk_size = 64
);

// Col-major variants: return (D, nmol) and (D, total_naq) respectively.
// Used by SVD/QR solvers to avoid an extra transpose.
torch::Tensor features_elemental_col_major(
    const torch::Tensor &X, const torch::Tensor &Q, const torch::Tensor &N, const torch::Tensor &W,
    const torch::Tensor &b
);

torch::Tensor gradient_elemental_col_major(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &Q, const torch::Tensor &N,
    const torch::Tensor &W, const torch::Tensor &b, int chunk_size = 64
);

std::tuple<torch::Tensor, torch::Tensor> gramian_elemental_rfp(
    const torch::Tensor &X, const torch::Tensor &Q, const torch::Tensor &N, const torch::Tensor &W,
    const torch::Tensor &b, const torch::Tensor &Y, int chunk_size
);

torch::Tensor predict_energy_elemental(
    const torch::Tensor &X, const torch::Tensor &Q, const torch::Tensor &N, const torch::Tensor &W,
    const torch::Tensor &b, const torch::Tensor &weights, int chunk_size
);

std::tuple<torch::Tensor, torch::Tensor> full_gramian_elemental_rfp(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &Q, const torch::Tensor &N,
    const torch::Tensor &W, const torch::Tensor &b, const torch::Tensor &Y, const torch::Tensor &F,
    int energy_chunk, int gradient_chunk
);

torch::Tensor predict_force_elemental(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &Q, const torch::Tensor &N,
    const torch::Tensor &W, const torch::Tensor &b, const torch::Tensor &weights, int chunk_size
);

torch::Tensor predict_force_elemental_cached_topology(
    const torch::Tensor &X, const torch::Tensor &dX, const torch::Tensor &Q, const torch::Tensor &N,
    const torch::Tensor &W, const torch::Tensor &b, const torch::Tensor &weights,
    const torch::Tensor &offsets, const std::vector<torch::Tensor> &atom_maps,
    const std::vector<torch::Tensor> &row_meta, const std::vector<int> &total_rows_host,
    int total_grads, int chunk_size
);

}  // namespace kf::cuda::rff
