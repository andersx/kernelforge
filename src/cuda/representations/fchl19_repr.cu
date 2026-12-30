// cuda_fchl19_repr.cu — GPU-accelerated FCHL19 forward + gradient (FP32 & FP64).
//
// Public functions (namespace kf::cuda::fchl19):
//
//   generate(coords, Q, N, nelements, ...)
//       Batched FCHL19 ACSF representation for nm padded molecules.
//       Returns (nm, max_atoms, rep_size) CUDA tensor matching coords.dtype.
//
//   generate_with_gradients(coords, Q, N, nelements, ...)
//       Returns (rep, grad) where grad has shape
//       (nm, max_atoms, rep_size, max_atoms, 3) in coords.dtype.
//
//   generate_with_gradients_md_single(coords, Q, N, nelements, ...)
//       Single-molecule (nm == 1) MD-oriented gradient kernel path.
//
// Parallelism (batched kernels):
//   Grid  = (nm * max_atoms,) blocks; each block owns one center atom (m, i).
//   Block = dim3(BLOCK_X=16, BLOCK_Y=8) = 128 threads (or dim3(1,1) when deterministic=true).
//   Two-body  : threads stripe over neighbors j in [0, natoms) via tid.
//   Three-body: j strides threadIdx.x, k = j+1+threadIdx.y strides threadIdx.y.
//
// Shared memory layout per block (dynamic, 8-byte aligned for double):
//   sh_coords  [max_atoms * 3]   T
//   sh_rep     [rep_size]        T
//   sh_Z       [max_atoms]       int32

#include "cuda/representations/fchl19_repr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "cuda/common/cuda_check.cuh"
#include "cuda/common/device.cuh"
#include <torch/extension.h>

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

#define BLOCK_X 16
#define BLOCK_Y 8
#define MD_TWO_BODY_BLOCK 96
#define MD_THREE_BODY_BLOCK 128
#define MAX_NABASIS 32  // compile-time upper bound for angular harmonics (nFourier <= 16)

namespace {

// ---------------------------------------------------------------------------
// Typed IEEE-754 device math helpers (compiled without --use_fast_math)
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T kf_pi();
template <>
__device__ __forceinline__ float kf_pi<float>() {
    return 3.14159265358979323846f;
}
template <>
__device__ __forceinline__ double kf_pi<double>() {
    return 3.14159265358979323846;
}

template <typename T>
__device__ __forceinline__ T kf_sqrt_2pi();
template <>
__device__ __forceinline__ float kf_sqrt_2pi<float>() {
    return 2.50662827463100024161f;
}
template <>
__device__ __forceinline__ double kf_sqrt_2pi<double>() {
    return 2.50662827463100024161;
}

template <typename T>
__device__ __forceinline__ T kf_eps();
template <>
__device__ __forceinline__ float kf_eps<float>() {
    return 1e-10f;
}
template <>
__device__ __forceinline__ double kf_eps<double>() {
    return 1e-12;
}

// Rounding error of sin(theta) = ||e_ij x e_ik|| for a collinear triplet. The unit vectors come
// from differences of stored coordinates, so the error grows with the distance from the origin
// (coord_max: largest |coordinate| of the centre) relative to the bond lengths. At or below it
// the direction of the plane normal is noise, and the gradient of sin(o*theta), which has a
// cusp at 0 and pi, is set to zero (symmetric subgradient). Cosine harmonics T_o(cos theta)
// never divide by sin(theta) and need no threshold.
template <typename T>
__device__ __forceinline__ T sin_rounding_error_dev(T coord_max, T invrij, T invrik) {
    constexpr T eps = std::is_same_v<T, double> ? T(2.220446049250313e-16) : T(1.1920929e-7);
    return T(2) * eps * (T(3) + coord_max * (invrij + invrik));
}

__device__ __forceinline__ float kf_sqrt(float x) {
    return sqrtf(x);
}
__device__ __forceinline__ double kf_sqrt(double x) {
    return sqrt(x);
}

__device__ __forceinline__ float kf_exp(float x) {
    return expf(x);
}
__device__ __forceinline__ double kf_exp(double x) {
    return exp(x);
}

__device__ __forceinline__ float kf_log(float x) {
    return logf(x);
}
__device__ __forceinline__ double kf_log(double x) {
    return log(x);
}

__device__ __forceinline__ float kf_log1p(float x) {
    return log1pf(x);
}
__device__ __forceinline__ double kf_log1p(double x) {
    return log1p(x);
}

__device__ __forceinline__ float kf_sin(float x) {
    return sinf(x);
}
__device__ __forceinline__ double kf_sin(double x) {
    return sin(x);
}

__device__ __forceinline__ float kf_cos(float x) {
    return cosf(x);
}
__device__ __forceinline__ double kf_cos(double x) {
    return cos(x);
}

__device__ __forceinline__ float kf_pow(float x, float y) {
    return powf(x, y);
}
__device__ __forceinline__ double kf_pow(double x, double y) {
    return pow(x, y);
}

__device__ __forceinline__ float kf_abs(float x) {
    return fabsf(x);
}
__device__ __forceinline__ double kf_abs(double x) {
    return fabs(x);
}

__device__ __forceinline__ float kf_max(float a, float b) {
    return fmaxf(a, b);
}
__device__ __forceinline__ double kf_max(double a, double b) {
    return fmax(a, b);
}

__device__ __forceinline__ float kf_min(float a, float b) {
    return fminf(a, b);
}
__device__ __forceinline__ double kf_min(double a, double b) {
    return fmin(a, b);
}

// ---------------------------------------------------------------------------
// Device geometry & angular helpers
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T dist3_dev(const T *__restrict__ sh_coords, int a, int b) {
    const T dx = sh_coords[b * 3 + 0] - sh_coords[a * 3 + 0];
    const T dy = sh_coords[b * 3 + 1] - sh_coords[a * 3 + 1];
    const T dz = sh_coords[b * 3 + 2] - sh_coords[a * 3 + 2];
    return kf_sqrt(dx * dx + dy * dy + dz * dz);
}

// Symmetric element pair index: p, q in [0, nelements) -> [0, nelements*(nelements+1)/2)
__device__ __forceinline__ int pair_index_dev(int nelements, int p, int q) {
    if (p > q) {
        int tmp = p;
        p = q;
        q = tmp;
    }
    return p * nelements - p * (p + 1) / 2 + q;
}

template <typename T>
__device__ __forceinline__ T
sin_from_unit_vectors_dev(T eij0, T eij1, T eij2, T eik0, T eik1, T eik2) {
    const T cx = eij1 * eik2 - eij2 * eik1;
    const T cy = eij2 * eik0 - eij0 * eik2;
    const T cz = eij0 * eik1 - eij1 * eik0;
    return kf_sqrt(cx * cx + cy * cy + cz * cz);
}

template <typename T>
struct TripletAngleGeomDev {
    T cos_i;
    T sin_i;
    T dcos_i0, dcos_i1, dcos_i2;
    T dcos_j0, dcos_j1, dcos_j2;
    T dcos_k0, dcos_k1, dcos_k2;
    T gperp_i0, gperp_i1, gperp_i2;
    T gperp_j0, gperp_j1, gperp_j2;
    T gperp_k0, gperp_k1, gperp_k2;
};

template <typename T>
__device__ __forceinline__ TripletAngleGeomDev<T> compute_triplet_angle_geom_dev(
    T eij0, T eij1, T eij2, T eik0, T eik1, T eik2, T invrij, T invrik, T coord_max
) {
    TripletAngleGeomDev<T> g;
    g.cos_i = kf_max(T(-1), kf_min(T(1), eij0 * eik0 + eij1 * eik1 + eij2 * eik2));
    const T cx = eij1 * eik2 - eij2 * eik1;
    const T cy = eij2 * eik0 - eij0 * eik2;
    const T cz = eij0 * eik1 - eij1 * eik0;
    g.sin_i = kf_sqrt(cx * cx + cy * cy + cz * cz);

    // BAC-CAB identity:
    //   c x e_ij = e_ik - cos(theta_i) * e_ij
    //   e_ik x c = e_ij - cos(theta_i) * e_ik
    g.dcos_j0 = (cy * eij2 - cz * eij1) * invrij;
    g.dcos_j1 = (cz * eij0 - cx * eij2) * invrij;
    g.dcos_j2 = (cx * eij1 - cy * eij0) * invrij;

    g.dcos_k0 = (eik1 * cz - eik2 * cy) * invrik;
    g.dcos_k1 = (eik2 * cx - eik0 * cz) * invrik;
    g.dcos_k2 = (eik0 * cy - eik1 * cx) * invrik;

    g.dcos_i0 = -(g.dcos_j0 + g.dcos_k0);
    g.dcos_i1 = -(g.dcos_j1 + g.dcos_k1);
    g.dcos_i2 = -(g.dcos_j2 + g.dcos_k2);

    if (g.sin_i > sin_rounding_error_dev(coord_max, invrij, invrik)) {
        const T inv_sin = T(1) / g.sin_i;
        const T chx = cx * inv_sin;
        const T chy = cy * inv_sin;
        const T chz = cz * inv_sin;

        g.gperp_j0 = (chy * eij2 - chz * eij1) * invrij;
        g.gperp_j1 = (chz * eij0 - chx * eij2) * invrij;
        g.gperp_j2 = (chx * eij1 - chy * eij0) * invrij;

        g.gperp_k0 = (eik1 * chz - eik2 * chy) * invrik;
        g.gperp_k1 = (eik2 * chx - eik0 * chz) * invrik;
        g.gperp_k2 = (eik0 * chy - eik1 * chx) * invrik;

        g.gperp_i0 = -(g.gperp_j0 + g.gperp_k0);
        g.gperp_i1 = -(g.gperp_j1 + g.gperp_k1);
        g.gperp_i2 = -(g.gperp_j2 + g.gperp_k2);
    } else {
        g.gperp_i0 = g.gperp_i1 = g.gperp_i2 = T(0);
        g.gperp_j0 = g.gperp_j1 = g.gperp_j2 = T(0);
        g.gperp_k0 = g.gperp_k1 = g.gperp_k2 = T(0);
    }
    return g;
}

template <typename T>
struct AtmGradDev {
    T i0, i1, i2;
    T j0, j1, j2;
    T k0, k1, k2;
};

template <typename T>
__device__ __forceinline__ AtmGradDev<T> compute_atm_grad_rel_dev(
    T eij0, T eij1, T eij2, T eik0, T eik1, T eik2, T ejk0, T ejk1, T ejk2, T invrij, T invrik,
    T invrjk, T cos_i, T cos_j, T cos_k, const TripletAngleGeomDev<T> &ag, T three_body_decay,
    T three_body_weight, T invr_atm, T atm
) {
    const T atm_pref = T(3) * invr_atm * three_body_weight;
    const T ci_w = atm_pref * cos_j * cos_k;
    const T cj_w = atm_pref * cos_k * cos_i;
    const T ck_w = atm_pref * cos_i * cos_j;

    // nabla cos(theta_j) where cos_j = (-e_ij) . e_jk
    const T dcosj_i0 = (ejk0 + cos_j * eij0) * invrij;
    const T dcosj_i1 = (ejk1 + cos_j * eij1) * invrij;
    const T dcosj_i2 = (ejk2 + cos_j * eij2) * invrij;
    const T dcosj_k0 = (-eij0 - cos_j * ejk0) * invrjk;
    const T dcosj_k1 = (-eij1 - cos_j * ejk1) * invrjk;
    const T dcosj_k2 = (-eij2 - cos_j * ejk2) * invrjk;
    const T dcosj_j0 = -(dcosj_i0 + dcosj_k0);
    const T dcosj_j1 = -(dcosj_i1 + dcosj_k1);
    const T dcosj_j2 = -(dcosj_i2 + dcosj_k2);

    // nabla cos(theta_k) where cos_k = e_ik . e_jk
    const T dcosk_i0 = (-ejk0 + cos_k * eik0) * invrik;
    const T dcosk_i1 = (-ejk1 + cos_k * eik1) * invrik;
    const T dcosk_i2 = (-ejk2 + cos_k * eik2) * invrik;
    const T dcosk_j0 = (-eik0 + cos_k * ejk0) * invrjk;
    const T dcosk_j1 = (-eik1 + cos_k * ejk1) * invrjk;
    const T dcosk_j2 = (-eik2 + cos_k * ejk2) * invrjk;
    const T dcosk_k0 = -(dcosk_i0 + dcosk_j0);
    const T dcosk_k1 = -(dcosk_i1 + dcosk_j1);
    const T dcosk_k2 = -(dcosk_i2 + dcosk_j2);

    const T p_atm = three_body_decay * atm;
    const T dp_i0 = p_atm * (eij0 * invrij + eik0 * invrik);
    const T dp_i1 = p_atm * (eij1 * invrij + eik1 * invrik);
    const T dp_i2 = p_atm * (eij2 * invrij + eik2 * invrik);
    const T dp_j0 = p_atm * (-eij0 * invrij + ejk0 * invrjk);
    const T dp_j1 = p_atm * (-eij1 * invrij + ejk1 * invrjk);
    const T dp_j2 = p_atm * (-eij2 * invrij + ejk2 * invrjk);
    const T dp_k0 = p_atm * (-eik0 * invrik - ejk0 * invrjk);
    const T dp_k1 = p_atm * (-eik1 * invrik - ejk1 * invrjk);
    const T dp_k2 = p_atm * (-eik2 * invrik - ejk2 * invrjk);

    AtmGradDev<T> out;
    out.i0 = ci_w * ag.dcos_i0 + cj_w * dcosj_i0 + ck_w * dcosk_i0 + dp_i0;
    out.i1 = ci_w * ag.dcos_i1 + cj_w * dcosj_i1 + ck_w * dcosk_i1 + dp_i1;
    out.i2 = ci_w * ag.dcos_i2 + cj_w * dcosj_i2 + ck_w * dcosk_i2 + dp_i2;

    out.j0 = ci_w * ag.dcos_j0 + cj_w * dcosj_j0 + ck_w * dcosk_j0 + dp_j0;
    out.j1 = ci_w * ag.dcos_j1 + cj_w * dcosj_j1 + ck_w * dcosk_j1 + dp_j1;
    out.j2 = ci_w * ag.dcos_j2 + cj_w * dcosj_j2 + ck_w * dcosk_j2 + dp_j2;

    out.k0 = ci_w * ag.dcos_k0 + cj_w * dcosj_k0 + ck_w * dcosk_k0 + dp_k0;
    out.k1 = ci_w * ag.dcos_k1 + cj_w * dcosj_k1 + ck_w * dcosk_k1 + dp_k1;
    out.k2 = ci_w * ag.dcos_k2 + cj_w * dcosj_k2 + ck_w * dcosk_k2 + dp_k2;
    return out;
}

template <typename T>
__device__ __forceinline__ void eval_odd_fourier_values_dev(
    T cos_i, T sin_i, const T *__restrict__ d_ang_w, int n_harm, int nabasis, T *angular
) {
    const T two_c2 = T(2) * (T(2) * cos_i * cos_i - T(1));
    T T_prev = cos_i;
    T T_curr = cos_i;
    T U_prev = T(-1);
    T U_curr = T(1);

    for (int l = 0; l < n_harm; ++l) {
        const T w = d_ang_w[l];
        angular[2 * l] = w * T_curr;
        if (2 * l + 1 < nabasis) {
            angular[2 * l + 1] = w * sin_i * U_curr;
        }
        const T T_next = two_c2 * T_curr - T_prev;
        const T U_next = two_c2 * U_curr - U_prev;
        T_prev = T_curr;
        T_curr = T_next;
        U_prev = U_curr;
        U_curr = U_next;
    }
}

template <typename T>
__device__ __forceinline__ void eval_odd_fourier_values_and_derivs_dev(
    T cos_i, T sin_i, const T *__restrict__ d_ang_w, int n_harm, int nabasis, T *angular,
    T *d_angular
) {
    const T two_c2 = T(2) * (T(2) * cos_i * cos_i - T(1));
    T T_prev = cos_i;
    T T_curr = cos_i;
    T U_prev = T(-1);
    T U_curr = T(1);

    for (int l = 0; l < n_harm; ++l) {
        const T o = static_cast<T>(2 * l + 1);
        const T w = d_ang_w[l];
        angular[2 * l] = w * T_curr;
        d_angular[2 * l] = w * o * U_curr;
        if (2 * l + 1 < nabasis) {
            angular[2 * l + 1] = w * sin_i * U_curr;
            d_angular[2 * l + 1] = -w * o * T_curr;
        }
        const T T_next = two_c2 * T_curr - T_prev;
        const T U_next = two_c2 * U_curr - U_prev;
        T_prev = T_curr;
        T_curr = T_next;
        U_prev = U_curr;
        U_curr = U_next;
    }
}

// ---------------------------------------------------------------------------
// Per-device cached sharedMemPerBlock limit.
// ---------------------------------------------------------------------------
int shared_mem_per_block_cached(int device) {
    static std::mutex mtx;
    static std::unordered_map<int, int> cache;
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = cache.find(device);
        if (it != cache.end()) return it->second;
    }
    int value = 0;
    KF_CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMaxSharedMemoryPerBlock, device));
    {
        std::lock_guard<std::mutex> lock(mtx);
        cache[device] = value;
    }
    return value;
}

// ---------------------------------------------------------------------------
// FCHL19 forward kernel (templated on float / double)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void fchl19_forward_kernel(
    const T *__restrict__ coords,     // (nm, max_atoms, 3)
    const int *__restrict__ Q,        // (nm, max_atoms) element indices
    const int *__restrict__ N,        // (nm,)           active atom counts
    T *out,                           // (nm, max_atoms, rep_size)
    const T *__restrict__ d_log_Rs2,  // (nbasis2,)
    const T *__restrict__ d_inv_Rs2,  // (nbasis2,)
    const T *__restrict__ d_Rs3,      // (nbasis3,)
    const T *__restrict__ d_ang_w,    // (n_harm,)
    int nm, int max_atoms, int rep_size, int nelements, int nbasis2, int nbasis3, int nabasis,
    int n_harm, T eta2, T eta3, T rcut, T acut, T two_body_decay, T three_body_decay,
    T three_body_weight
) {
    const int bid = blockIdx.x;
    const int m = bid / max_atoms;
    const int i = bid % max_atoms;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    if (m >= nm) return;

    const int natoms = N[m];

    // Inactive atom slot: zero the output and return.
    if (i >= natoms) {
        T *dst = out + ((long long)m * max_atoms + i) * rep_size;
        for (int r = tid; r < rep_size; r += nthreads)
            dst[r] = T(0);
        return;
    }

    // Dynamic shared memory layout (T arrays first for 8-byte alignment in FP64)
    extern __shared__ unsigned char smem[];
    T *sh_coords = reinterpret_cast<T *>(smem);
    T *sh_rep = sh_coords + max_atoms * 3;
    int *sh_Z = reinterpret_cast<int *>(sh_rep + rep_size);

    const T *mol_coords = coords + (long long)m * max_atoms * 3;
    const int *mol_Q = Q + (long long)m * max_atoms;

    for (int a = tid; a < natoms * 3; a += nthreads)
        sh_coords[a] = mol_coords[a];
    for (int a = tid; a < natoms; a += nthreads)
        sh_Z[a] = mol_Q[a];
    for (int r = tid; r < rep_size; r += nthreads)
        sh_rep[r] = T(0);

    __syncthreads();

    // Two-body contributions
    const T eps = kf_eps<T>();
    const T inv_rcut = (rcut > T(0)) ? (T(1) / rcut) : T(0);
    const T pi_inv_rcut = kf_pi<T>() * inv_rcut;

    for (int j = tid; j < natoms; j += nthreads) {
        if (j == i) continue;
        const T rij = dist3_dev(sh_coords, i, j);
        if (rij > rcut) continue;

        const int elem_j = sh_Z[j];
        const T rij2 = rij * rij;
        const T t = eta2 / kf_max(rij2, eps);
        const T log1pt = kf_log1p(t);
        const T sigma = kf_sqrt(kf_max(log1pt, T(0)));
        if (sigma < eps) continue;

        const T mu = kf_log(rij) - T(0.5) * log1pt;
        const T decay_ij = (rcut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_rcut * rij) + T(1))) : T(1);
        const T inv_pref = decay_ij / (sigma * kf_sqrt_2pi<T>() * kf_pow(rij, two_body_decay));
        const T inv_sig_sq = T(1) / log1pt;

        const int base_j = elem_j * nbasis2;
        for (int k = 0; k < nbasis2; ++k) {
            const T dlog = d_log_Rs2[k] - mu;
            const T g = kf_exp(T(-0.5) * dlog * dlog * inv_sig_sq);
            const T val = inv_pref * g * d_inv_Rs2[k];
            atomicAdd(&sh_rep[base_j + k], val);
        }
    }

    __syncthreads();

    // Three-body contributions
    const T inv_acut = (acut > T(0)) ? (T(1) / acut) : T(0);
    const T pi_inv_acut = kf_pi<T>() * inv_acut;
    const int three_offset = nelements * nbasis2;

    const T Bx = sh_coords[i * 3 + 0];
    const T By = sh_coords[i * 3 + 1];
    const T Bz = sh_coords[i * 3 + 2];

    for (int j = threadIdx.x; j < natoms; j += blockDim.x) {
        if (j == i) continue;
        const T rij = dist3_dev(sh_coords, i, j);
        if (rij > acut) continue;
        const T Ax = sh_coords[j * 3 + 0];
        const T Ay = sh_coords[j * 3 + 1];
        const T Az = sh_coords[j * 3 + 2];
        const T inv_rij = T(1) / kf_max(rij, eps);
        const T eij0 = (Ax - Bx) * inv_rij;
        const T eij1 = (Ay - By) * inv_rij;
        const T eij2 = (Az - Bz) * inv_rij;
        const T decay_ij = (acut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_acut * rij) + T(1))) : T(1);
        const int elem_j = sh_Z[j];

        for (int k = j + 1 + threadIdx.y; k < natoms; k += blockDim.y) {
            if (k == i) continue;
            const T rik = dist3_dev(sh_coords, i, k);
            if (rik > acut) continue;
            const T rjk = dist3_dev(sh_coords, j, k);

            const T Cx = sh_coords[k * 3 + 0];
            const T Cy = sh_coords[k * 3 + 1];
            const T Cz = sh_coords[k * 3 + 2];

            const T inv_rik = T(1) / kf_max(rik, eps);
            const T inv_rjk = T(1) / kf_max(rjk, eps);

            const T eik0 = (Cx - Bx) * inv_rik;
            const T eik1 = (Cy - By) * inv_rik;
            const T eik2 = (Cz - Bz) * inv_rik;
            const T ejk0 = (Cx - Ax) * inv_rjk;
            const T ejk1 = (Cy - Ay) * inv_rjk;
            const T ejk2 = (Cz - Az) * inv_rjk;

            const T cos_i = kf_max(T(-1), kf_min(T(1), eij0 * eik0 + eij1 * eik1 + eij2 * eik2));
            const T cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
            const T cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

            const T atm_denom = kf_pow(kf_max(rij * rik * rjk, eps), three_body_decay);
            const T ksi3 = (T(1) + T(3) * cos_i * cos_j * cos_k) * (three_body_weight / atm_denom);

            const T decay_ik = (acut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_acut * rik) + T(1))) : T(1);
            const T decay_prod = decay_ij * decay_ik;

            const T rbar = T(0.5) * (rij + rik);
            const int elem_k = sh_Z[k];
            const int pair_idx = pair_index_dev(nelements, elem_j, elem_k);
            const int base = three_offset + pair_idx * (nbasis3 * nabasis);

            const T sin_i = sin_from_unit_vectors_dev(eij0, eij1, eij2, eik0, eik1, eik2);
            T angular[MAX_NABASIS];
            eval_odd_fourier_values_dev(cos_i, sin_i, d_ang_w, n_harm, nabasis, angular);

            for (int l = 0; l < nbasis3; ++l) {
                const T dr = rbar - d_Rs3[l];
                const T radial = kf_exp(-eta3 * dr * dr) * decay_prod;
                const T scale = radial * ksi3;
                const int z0 = base + l * nabasis;
                for (int a = 0; a < nabasis; ++a)
                    atomicAdd(&sh_rep[z0 + a], angular[a] * scale);
            }
        }
    }

    __syncthreads();

    T *dst = out + ((long long)m * max_atoms + i) * rep_size;
    for (int r = tid; r < rep_size; r += nthreads)
        dst[r] = sh_rep[r];
}

// ---------------------------------------------------------------------------
// FCHL19 batched gradient kernel (templated on float / double)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void fchl19_grad_kernel(
    const T *__restrict__ coords, const int *__restrict__ Q, const int *__restrict__ N, T *rep,
    T *grad, const T *__restrict__ d_log_Rs2, const T *__restrict__ d_inv_Rs2,
    const T *__restrict__ d_Rs3, const T *__restrict__ d_ang_w, int nm, int max_atoms, int rep_size,
    int nelements, int nbasis2, int nbasis3, int nabasis, int n_harm, T eta2, T eta3, T rcut,
    T acut, T two_body_decay, T three_body_decay, T three_body_weight
) {
    const int bid = blockIdx.x;
    const int m = bid / max_atoms;
    const int i = bid % max_atoms;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    if (m >= nm) return;
    const int natoms = N[m];
    if (i >= natoms) return;

    extern __shared__ unsigned char smem[];
    T *sh_coords = reinterpret_cast<T *>(smem);
    T *sh_rep = sh_coords + max_atoms * 3;
    int *sh_Z = reinterpret_cast<int *>(sh_rep + rep_size);

    const T *mol_coords = coords + (long long)m * max_atoms * 3;
    const int *mol_Q = Q + (long long)m * max_atoms;

    for (int a = tid; a < natoms * 3; a += nthreads)
        sh_coords[a] = mol_coords[a];
    for (int a = tid; a < natoms; a += nthreads)
        sh_Z[a] = mol_Q[a];
    for (int r = tid; r < rep_size; r += nthreads)
        sh_rep[r] = T(0);

    __syncthreads();

    const T eps = kf_eps<T>();
    const T pi = kf_pi<T>();
    const T inv_rcut = (rcut > T(0)) ? (T(1) / rcut) : T(0);
    const T pi_inv_rcut = pi * inv_rcut;
    const long long rep_base = ((long long)m * max_atoms + i) * rep_size;
    const long long grad_base = (((long long)m * max_atoms + i) * rep_size) * max_atoms * 3;

    // Two-body contributions (simplified exact LogNormal derivative)
    for (int j = tid; j < natoms; j += nthreads) {
        if (j == i) continue;
        const T rij = dist3_dev(sh_coords, i, j);
        if (rij > rcut) continue;

        const T rij2 = rij * rij;
        const T invr = T(1) / kf_max(rij, eps);
        const T invr2 = T(1) / kf_max(rij2, eps);
        const T s2 = kf_log1p(eta2 * invr2);
        const T sigma = kf_sqrt(kf_max(s2, T(0)));
        if (sigma < eps) continue;
        const T inv_s2 = T(1) / s2;
        const T mu = kf_log(rij) - T(0.5) * s2;
        const T decay_ij = (rcut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_rcut * rij) + T(1))) : T(1);
        const T scaling = kf_pow(rij, -two_body_decay);
        const T inv_pref_common = T(1) / (sigma * kf_sqrt_2pi<T>());

        const T ddecay_dr =
            (rcut > T(0)) ? (T(-0.5) * pi_inv_rcut * kf_sin(pi_inv_rcut * rij)) : T(0);
        const T dscal_dr = -two_body_decay * scaling * invr;
        const T pref_dr_common = ddecay_dr * scaling + decay_ij * dscal_dr;
        const T decay_scaling = decay_ij * scaling;
        const T inv_r_r2_eta2_s2 = invr / ((rij2 + eta2) * s2);
        const T r2_2eta2 = rij2 + T(2) * eta2;

        const T ux0 = (sh_coords[i * 3 + 0] - sh_coords[j * 3 + 0]) * invr;
        const T ux1 = (sh_coords[i * 3 + 1] - sh_coords[j * 3 + 1]) * invr;
        const T ux2 = (sh_coords[i * 3 + 2] - sh_coords[j * 3 + 2]) * invr;

        const int feat_base = sh_Z[j] * nbasis2;
        for (int k = 0; k < nbasis2; ++k) {
            const T dk = d_log_Rs2[k] - mu;
            const T dk2_inv_s2 = dk * dk * inv_s2;
            const T g_k = (inv_pref_common * d_inv_Rs2[k]) * kf_exp(T(-0.5) * dk2_inv_s2);
            const T val = decay_scaling * g_k;
            const long long f = feat_base + k;
            atomicAdd(&sh_rep[f], val);

            const T dg_dr = g_k * (dk * r2_2eta2 - eta2 * (dk2_inv_s2 - T(1))) * inv_r_r2_eta2_s2;
            const T dval_dr = pref_dr_common * g_k + decay_scaling * dg_dr;

            const T p0 = dval_dr * ux0;
            const T p1 = dval_dr * ux1;
            const T p2 = dval_dr * ux2;

            atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + 0], p0);
            atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + 0], -p0);
            atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + 1], p1);
            atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + 1], -p1);
            atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + 2], p2);
            atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + 2], -p2);
        }
    }

    __syncthreads();

    // Three-body contributions
    const T inv_acut = (acut > T(0)) ? (T(1) / acut) : T(0);
    const T pi_inv_acut = pi * inv_acut;
    const int three_offset = nelements * nbasis2;

    const T Bx = sh_coords[i * 3 + 0];
    const T By = sh_coords[i * 3 + 1];
    const T Bz = sh_coords[i * 3 + 2];
    const T coord_max = kf_max(kf_abs(Bx), kf_max(kf_abs(By), kf_abs(Bz)));

    for (int j = threadIdx.x; j < natoms; j += blockDim.x) {
        if (j == i) continue;
        const T rij = dist3_dev(sh_coords, i, j);
        if (rij > acut) continue;
        const T invrij = T(1) / kf_max(rij, eps);
        const T Ax = sh_coords[j * 3 + 0];
        const T Ay = sh_coords[j * 3 + 1];
        const T Az = sh_coords[j * 3 + 2];

        const T eij0 = (Ax - Bx) * invrij;
        const T eij1 = (Ay - By) * invrij;
        const T eij2 = (Az - Bz) * invrij;
        const T decay_ij = (acut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_acut * rij) + T(1))) : T(1);
        const T s_ij = (acut > T(0)) ? (T(0.5) * pi_inv_acut * kf_sin(pi_inv_acut * rij)) : T(0);
        const T d_ijd0 = s_ij * eij0;
        const T d_ijd1 = s_ij * eij1;
        const T d_ijd2 = s_ij * eij2;
        const int elem_j = sh_Z[j];

        for (int k = j + 1 + threadIdx.y; k < natoms; k += blockDim.y) {
            if (k == i) continue;
            const T rik = dist3_dev(sh_coords, i, k);
            if (rik > acut) continue;
            const T rjk = dist3_dev(sh_coords, j, k);
            const T invrik = T(1) / kf_max(rik, eps);
            const T invrjk = T(1) / kf_max(rjk, eps);

            const T Cx = sh_coords[k * 3 + 0];
            const T Cy = sh_coords[k * 3 + 1];
            const T Cz = sh_coords[k * 3 + 2];

            const T eik0 = (Cx - Bx) * invrik;
            const T eik1 = (Cy - By) * invrik;
            const T eik2 = (Cz - Bz) * invrik;
            const T ejk0 = (Cx - Ax) * invrjk;
            const T ejk1 = (Cy - Ay) * invrjk;
            const T ejk2 = (Cz - Az) * invrjk;

            const TripletAngleGeomDev<T> ag = compute_triplet_angle_geom_dev(
                eij0,
                eij1,
                eij2,
                eik0,
                eik1,
                eik2,
                invrij,
                invrik,
                coord_max
            );
            const T cos_i = ag.cos_i;
            const T cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
            const T cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

            T angular[MAX_NABASIS];
            T d_angular[MAX_NABASIS];
            eval_odd_fourier_values_and_derivs_dev(
                cos_i,
                ag.sin_i,
                d_ang_w,
                n_harm,
                nabasis,
                angular,
                d_angular
            );

            const T decay_ik = (acut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_acut * rik) + T(1))) : T(1);
            const T s_ik =
                (acut > T(0)) ? (T(0.5) * pi_inv_acut * kf_sin(pi_inv_acut * rik)) : T(0);
            const T d_ikd0 = s_ik * eik0;
            const T d_ikd1 = s_ik * eik1;
            const T d_ikd2 = s_ik * eik2;

            const T dec_i0 = d_ijd0 * decay_ik + decay_ij * d_ikd0;
            const T dec_i1 = d_ijd1 * decay_ik + decay_ij * d_ikd1;
            const T dec_i2 = d_ijd2 * decay_ik + decay_ij * d_ikd2;
            const T dec_j0 = -d_ijd0 * decay_ik;
            const T dec_j1 = -d_ijd1 * decay_ik;
            const T dec_j2 = -d_ijd2 * decay_ik;
            const T dec_k0 = -decay_ij * d_ikd0;
            const T dec_k1 = -decay_ij * d_ikd1;
            const T dec_k2 = -decay_ij * d_ikd2;

            const T invr_atm = kf_pow(invrij * invrjk * invrik, three_body_decay);
            const T atm = (T(1) + T(3) * cos_i * cos_j * cos_k) * invr_atm * three_body_weight;
            const AtmGradDev<T> atm_g = compute_atm_grad_rel_dev(
                eij0,
                eij1,
                eij2,
                eik0,
                eik1,
                eik2,
                ejk0,
                ejk1,
                ejk2,
                invrij,
                invrik,
                invrjk,
                cos_i,
                cos_j,
                cos_k,
                ag,
                three_body_decay,
                three_body_weight,
                invr_atm,
                atm
            );

            const T decay_prod = decay_ij * decay_ik;
            const T atm_decay = atm * decay_prod;

            const int elem_k = sh_Z[k];
            const int pair_idx = pair_index_dev(nelements, elem_j, elem_k);
            const int base = three_offset + pair_idx * (nbasis3 * nabasis);

            for (int l = 0; l < nbasis3; ++l) {
                const T rbar = T(0.5) * (rij + rik) - d_Rs3[l];
                const T rad_l = kf_exp(-eta3 * rbar * rbar);
                const T d_rad_l = rad_l * eta3 * rbar;
                const T scale_val = rad_l * atm_decay;

                const T dri0 = d_rad_l * (eij0 + eik0);
                const T dri1 = d_rad_l * (eij1 + eik1);
                const T dri2 = d_rad_l * (eij2 + eik2);
                const T drj0 = -d_rad_l * eij0;
                const T drj1 = -d_rad_l * eij1;
                const T drj2 = -d_rad_l * eij2;
                const T drk0 = -d_rad_l * eik0;
                const T drk1 = -d_rad_l * eik1;
                const T drk2 = -d_rad_l * eik2;

                const T ci0 = dri0 * atm_decay + rad_l * (atm_g.i0 * decay_prod + dec_i0 * atm);
                const T ci1 = dri1 * atm_decay + rad_l * (atm_g.i1 * decay_prod + dec_i1 * atm);
                const T ci2 = dri2 * atm_decay + rad_l * (atm_g.i2 * decay_prod + dec_i2 * atm);
                const T cj0 = drj0 * atm_decay + rad_l * (atm_g.j0 * decay_prod + dec_j0 * atm);
                const T cj1 = drj1 * atm_decay + rad_l * (atm_g.j1 * decay_prod + dec_j1 * atm);
                const T cj2 = drj2 * atm_decay + rad_l * (atm_g.j2 * decay_prod + dec_j2 * atm);
                const T ck0 = drk0 * atm_decay + rad_l * (atm_g.k0 * decay_prod + dec_k0 * atm);
                const T ck1 = drk1 * atm_decay + rad_l * (atm_g.k1 * decay_prod + dec_k1 * atm);
                const T ck2 = drk2 * atm_decay + rad_l * (atm_g.k2 * decay_prod + dec_k2 * atm);

                for (int aidx = 0; aidx < nabasis; ++aidx) {
                    const T ang = angular[aidx];
                    const T dang_s = d_angular[aidx] * scale_val;
                    const bool is_cos = ((aidx & 1) == 0);
                    const long long f = base + l * nabasis + aidx;
                    atomicAdd(&sh_rep[f], ang * scale_val);

                    const T gi0 = dang_s * (is_cos ? ag.dcos_i0 : ag.gperp_i0) + ang * ci0;
                    const T gi1 = dang_s * (is_cos ? ag.dcos_i1 : ag.gperp_i1) + ang * ci1;
                    const T gi2 = dang_s * (is_cos ? ag.dcos_i2 : ag.gperp_i2) + ang * ci2;
                    const T gj0 = dang_s * (is_cos ? ag.dcos_j0 : ag.gperp_j0) + ang * cj0;
                    const T gj1 = dang_s * (is_cos ? ag.dcos_j1 : ag.gperp_j1) + ang * cj1;
                    const T gj2 = dang_s * (is_cos ? ag.dcos_j2 : ag.gperp_j2) + ang * cj2;
                    const T gk0 = dang_s * (is_cos ? ag.dcos_k0 : ag.gperp_k0) + ang * ck0;
                    const T gk1 = dang_s * (is_cos ? ag.dcos_k1 : ag.gperp_k1) + ang * ck1;
                    const T gk2 = dang_s * (is_cos ? ag.dcos_k2 : ag.gperp_k2) + ang * ck2;

                    atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + 0], gi0);
                    atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + 1], gi1);
                    atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + 2], gi2);
                    atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + 0], gj0);
                    atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + 1], gj1);
                    atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + 2], gj2);
                    atomicAdd(&grad[grad_base + (f * max_atoms + k) * 3 + 0], gk0);
                    atomicAdd(&grad[grad_base + (f * max_atoms + k) * 3 + 1], gk1);
                    atomicAdd(&grad[grad_base + (f * max_atoms + k) * 3 + 2], gk2);
                }
            }
        }
    }

    __syncthreads();

    for (int r = tid; r < rep_size; r += nthreads)
        rep[rep_base + r] = sh_rep[r];
}

// ---------------------------------------------------------------------------
// MD-oriented single-molecule gradient kernels (templated on float / double)
// ---------------------------------------------------------------------------

template <typename T>
struct MdTwoBodyCommon {
    int valid;
    int feat_base;
    T inv_s2;
    T mu;
    T inv_pref_common;
    T pref_dr_common;
    T decay_scaling;
    T inv_r_r2_eta2_s2;
    T r2_2eta2;
    T ux[3];
};

template <typename T>
struct MdThreeBodyCommon {
    int valid;
    int base;
    T rij, rik;
    T eij0, eij1, eij2;
    T eik0, eik1, eik2;
    T decay_prod;
    T atm;
    T atm_decay;
    T angular[MAX_NABASIS];
    T d_angular[MAX_NABASIS];
    T dcos_i[3], dcos_j[3], dcos_k[3];
    T gperp_i[3], gperp_j[3], gperp_k[3];
    T atm_dec_i[3], atm_dec_j[3], atm_dec_k[3];  // atm_g * decay_prod + dec * atm
};

template <typename T>
__global__ void fchl19_md_single_two_body_grad_kernel(
    const T *__restrict__ coords, const int *__restrict__ Q, const int *__restrict__ N, T *rep,
    T *grad, const T *__restrict__ d_log_Rs2, const T *__restrict__ d_inv_Rs2, int max_atoms,
    int rep_size, int nbasis2, T eta2, T rcut, T two_body_decay
) {
    const int i = (int)blockIdx.x;
    const int j = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int natoms = N[0];

    extern __shared__ unsigned char smem[];
    T *sh_coords = reinterpret_cast<T *>(smem);
    int *sh_Z = reinterpret_cast<int *>(sh_coords + max_atoms * 3);

    for (int a = tid; a < natoms * 3; a += blockDim.x)
        sh_coords[a] = coords[a];
    for (int a = tid; a < natoms; a += blockDim.x)
        sh_Z[a] = Q[a];
    __syncthreads();

    __shared__ MdTwoBodyCommon<T> common;
    if (tid == 0) {
        common.valid = 0;
        if (i < natoms && j < natoms && i != j) {
            const T rij = dist3_dev(sh_coords, i, j);
            if (rij <= rcut) {
                const T eps = kf_eps<T>();
                const T rij2 = rij * rij;
                const T invr = T(1) / kf_max(rij, eps);
                const T invr2 = T(1) / kf_max(rij2, eps);
                const T s2 = kf_log1p(eta2 * invr2);
                const T sigma = kf_sqrt(kf_max(s2, T(0)));
                if (sigma >= eps) {
                    const T inv_rcut = (rcut > T(0)) ? (T(1) / rcut) : T(0);
                    const T pi_inv_rcut = kf_pi<T>() * inv_rcut;
                    const T decay_ij =
                        (rcut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_rcut * rij) + T(1))) : T(1);
                    const T scaling = kf_pow(rij, -two_body_decay);
                    const T ddecay_dr =
                        (rcut > T(0)) ? (T(-0.5) * pi_inv_rcut * kf_sin(pi_inv_rcut * rij)) : T(0);
                    const T dscal_dr = -two_body_decay * scaling * invr;

                    common.valid = 1;
                    common.feat_base = sh_Z[j] * nbasis2;
                    common.inv_s2 = T(1) / s2;
                    common.mu = kf_log(rij) - T(0.5) * s2;
                    common.inv_pref_common = T(1) / (sigma * kf_sqrt_2pi<T>());
                    common.pref_dr_common = ddecay_dr * scaling + decay_ij * dscal_dr;
                    common.decay_scaling = decay_ij * scaling;
                    common.inv_r_r2_eta2_s2 = invr / ((rij2 + eta2) * s2);
                    common.r2_2eta2 = rij2 + T(2) * eta2;
                    common.ux[0] = (sh_coords[i * 3 + 0] - sh_coords[j * 3 + 0]) * invr;
                    common.ux[1] = (sh_coords[i * 3 + 1] - sh_coords[j * 3 + 1]) * invr;
                    common.ux[2] = (sh_coords[i * 3 + 2] - sh_coords[j * 3 + 2]) * invr;
                }
            }
        }
    }
    __syncthreads();
    if (common.valid == 0) return;

    const long long rep_base = (long long)i * rep_size;
    const long long grad_base = ((long long)i * rep_size) * max_atoms * 3;
    const int total_items = nbasis2 * 3;

    for (int idx = tid; idx < total_items; idx += blockDim.x) {
        const int k = idx / 3;
        const int t = idx % 3;
        const T dk = d_log_Rs2[k] - common.mu;
        const T dk2_inv_s2 = dk * dk * common.inv_s2;
        const T g_k = (common.inv_pref_common * d_inv_Rs2[k]) * kf_exp(T(-0.5) * dk2_inv_s2);
        const long long f = common.feat_base + k;
        if (t == 0) {
            atomicAdd(&rep[rep_base + f], common.decay_scaling * g_k);
        }
        const T dg_dr =
            g_k * (dk * common.r2_2eta2 - eta2 * (dk2_inv_s2 - T(1))) * common.inv_r_r2_eta2_s2;
        const T dval_dr = common.pref_dr_common * g_k + common.decay_scaling * dg_dr;
        const T part = dval_dr * common.ux[t];
        atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + t], part);
        atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + t], -part);
    }
}

template <typename T>
__global__ void fchl19_md_single_three_body_grad_kernel(
    const T *__restrict__ coords, const int *__restrict__ Q, const int *__restrict__ N, T *rep,
    T *grad, const T *__restrict__ d_Rs3, const T *__restrict__ d_ang_w, int max_atoms,
    int rep_size, int nelements, int nbasis2, int nbasis3, int nabasis, int n_harm, T eta3, T acut,
    T three_body_decay, T three_body_weight
) {
    const int i = (int)blockIdx.x;
    const int j = (int)blockIdx.y;
    const int k = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int natoms = N[0];

    extern __shared__ unsigned char smem[];
    T *sh_coords = reinterpret_cast<T *>(smem);
    int *sh_Z = reinterpret_cast<int *>(sh_coords + max_atoms * 3);

    for (int a = tid; a < natoms * 3; a += blockDim.x)
        sh_coords[a] = coords[a];
    for (int a = tid; a < natoms; a += blockDim.x)
        sh_Z[a] = Q[a];
    __syncthreads();

    __shared__ MdThreeBodyCommon<T> common;
    if (tid == 0) {
        common.valid = 0;
        if (i < natoms && j < natoms && k < natoms && i != j && i != k && j < k) {
            const T rij = dist3_dev(sh_coords, i, j);
            const T rik = dist3_dev(sh_coords, i, k);
            if (rij <= acut && rik <= acut) {
                const T eps = kf_eps<T>();
                const T rjk = dist3_dev(sh_coords, j, k);
                const T invrij = T(1) / kf_max(rij, eps);
                const T invrik = T(1) / kf_max(rik, eps);
                const T invrjk = T(1) / kf_max(rjk, eps);

                const T Bx = sh_coords[i * 3 + 0];
                const T By = sh_coords[i * 3 + 1];
                const T Bz = sh_coords[i * 3 + 2];
                const T coord_max = kf_max(kf_abs(Bx), kf_max(kf_abs(By), kf_abs(Bz)));
                const T Ax = sh_coords[j * 3 + 0];
                const T Ay = sh_coords[j * 3 + 1];
                const T Az = sh_coords[j * 3 + 2];
                const T Cx = sh_coords[k * 3 + 0];
                const T Cy = sh_coords[k * 3 + 1];
                const T Cz = sh_coords[k * 3 + 2];

                const T eij0 = (Ax - Bx) * invrij;
                const T eij1 = (Ay - By) * invrij;
                const T eij2 = (Az - Bz) * invrij;
                const T eik0 = (Cx - Bx) * invrik;
                const T eik1 = (Cy - By) * invrik;
                const T eik2 = (Cz - Bz) * invrik;
                const T ejk0 = (Cx - Ax) * invrjk;
                const T ejk1 = (Cy - Ay) * invrjk;
                const T ejk2 = (Cz - Az) * invrjk;

                const TripletAngleGeomDev<T> ag = compute_triplet_angle_geom_dev(
                    eij0,
                    eij1,
                    eij2,
                    eik0,
                    eik1,
                    eik2,
                    invrij,
                    invrik,
                    coord_max
                );
                const T cos_i = ag.cos_i;
                const T cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
                const T cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

                eval_odd_fourier_values_and_derivs_dev(
                    cos_i,
                    ag.sin_i,
                    d_ang_w,
                    n_harm,
                    nabasis,
                    common.angular,
                    common.d_angular
                );

                const T inv_acut = (acut > T(0)) ? (T(1) / acut) : T(0);
                const T pi_inv_acut = kf_pi<T>() * inv_acut;
                const T decay_ij =
                    (acut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_acut * rij) + T(1))) : T(1);
                const T decay_ik =
                    (acut > T(0)) ? (T(0.5) * (kf_cos(pi_inv_acut * rik) + T(1))) : T(1);
                const T s_ij =
                    (acut > T(0)) ? (T(0.5) * pi_inv_acut * kf_sin(pi_inv_acut * rij)) : T(0);
                const T s_ik =
                    (acut > T(0)) ? (T(0.5) * pi_inv_acut * kf_sin(pi_inv_acut * rik)) : T(0);
                const T d_ijd0 = s_ij * eij0, d_ijd1 = s_ij * eij1, d_ijd2 = s_ij * eij2;
                const T d_ikd0 = s_ik * eik0, d_ikd1 = s_ik * eik1, d_ikd2 = s_ik * eik2;

                const T dec_i0 = d_ijd0 * decay_ik + decay_ij * d_ikd0;
                const T dec_i1 = d_ijd1 * decay_ik + decay_ij * d_ikd1;
                const T dec_i2 = d_ijd2 * decay_ik + decay_ij * d_ikd2;
                const T dec_j0 = -d_ijd0 * decay_ik;
                const T dec_j1 = -d_ijd1 * decay_ik;
                const T dec_j2 = -d_ijd2 * decay_ik;
                const T dec_k0 = -decay_ij * d_ikd0;
                const T dec_k1 = -decay_ij * d_ikd1;
                const T dec_k2 = -decay_ij * d_ikd2;

                const T invr_atm = kf_pow(invrij * invrjk * invrik, three_body_decay);
                const T atm = (T(1) + T(3) * cos_i * cos_j * cos_k) * invr_atm * three_body_weight;
                const AtmGradDev<T> atm_g = compute_atm_grad_rel_dev(
                    eij0,
                    eij1,
                    eij2,
                    eik0,
                    eik1,
                    eik2,
                    ejk0,
                    ejk1,
                    ejk2,
                    invrij,
                    invrik,
                    invrjk,
                    cos_i,
                    cos_j,
                    cos_k,
                    ag,
                    three_body_decay,
                    three_body_weight,
                    invr_atm,
                    atm
                );

                const T decay_prod = decay_ij * decay_ik;
                const int pair_idx = pair_index_dev(nelements, sh_Z[j], sh_Z[k]);

                common.valid = 1;
                common.base = nelements * nbasis2 + pair_idx * (nbasis3 * nabasis);
                common.rij = rij;
                common.rik = rik;
                common.eij0 = eij0;
                common.eij1 = eij1;
                common.eij2 = eij2;
                common.eik0 = eik0;
                common.eik1 = eik1;
                common.eik2 = eik2;
                common.decay_prod = decay_prod;
                common.atm = atm;
                common.atm_decay = atm * decay_prod;

                common.dcos_i[0] = ag.dcos_i0;
                common.dcos_i[1] = ag.dcos_i1;
                common.dcos_i[2] = ag.dcos_i2;
                common.dcos_j[0] = ag.dcos_j0;
                common.dcos_j[1] = ag.dcos_j1;
                common.dcos_j[2] = ag.dcos_j2;
                common.dcos_k[0] = ag.dcos_k0;
                common.dcos_k[1] = ag.dcos_k1;
                common.dcos_k[2] = ag.dcos_k2;

                common.gperp_i[0] = ag.gperp_i0;
                common.gperp_i[1] = ag.gperp_i1;
                common.gperp_i[2] = ag.gperp_i2;
                common.gperp_j[0] = ag.gperp_j0;
                common.gperp_j[1] = ag.gperp_j1;
                common.gperp_j[2] = ag.gperp_j2;
                common.gperp_k[0] = ag.gperp_k0;
                common.gperp_k[1] = ag.gperp_k1;
                common.gperp_k[2] = ag.gperp_k2;

                common.atm_dec_i[0] = atm_g.i0 * decay_prod + dec_i0 * atm;
                common.atm_dec_i[1] = atm_g.i1 * decay_prod + dec_i1 * atm;
                common.atm_dec_i[2] = atm_g.i2 * decay_prod + dec_i2 * atm;
                common.atm_dec_j[0] = atm_g.j0 * decay_prod + dec_j0 * atm;
                common.atm_dec_j[1] = atm_g.j1 * decay_prod + dec_j1 * atm;
                common.atm_dec_j[2] = atm_g.j2 * decay_prod + dec_j2 * atm;
                common.atm_dec_k[0] = atm_g.k0 * decay_prod + dec_k0 * atm;
                common.atm_dec_k[1] = atm_g.k1 * decay_prod + dec_k1 * atm;
                common.atm_dec_k[2] = atm_g.k2 * decay_prod + dec_k2 * atm;
            }
        }
    }
    __syncthreads();
    if (common.valid == 0) return;

    const long long rep_base = (long long)i * rep_size;
    const long long grad_base = ((long long)i * rep_size) * max_atoms * 3;
    const int feature_count = nbasis3 * nabasis;
    const int total_items = feature_count * 9;

    for (int idx = tid; idx < feature_count; idx += blockDim.x) {
        const int l = idx / nabasis;
        const int aidx = idx % nabasis;
        const T rbar = T(0.5) * (common.rij + common.rik) - d_Rs3[l];
        const T rad_l = kf_exp(-eta3 * rbar * rbar);
        atomicAdd(
            &rep[rep_base + common.base + l * nabasis + aidx],
            common.angular[aidx] * rad_l * common.atm_decay
        );
    }

    for (int item = tid; item < total_items; item += blockDim.x) {
        const int feature_idx = item / 9;
        const int atom_coord = item % 9;
        const int l = feature_idx / nabasis;
        const int aidx = feature_idx % nabasis;
        const int atom_sel = atom_coord / 3;
        const int coord = atom_coord % 3;

        const T rbar = T(0.5) * (common.rij + common.rik) - d_Rs3[l];
        const T rad_l = kf_exp(-eta3 * rbar * rbar);
        const T d_rad_l = rad_l * eta3 * rbar;
        const T scale_val = rad_l * common.atm_decay;
        const T ang = common.angular[aidx];
        const T dang_s = common.d_angular[aidx] * scale_val;
        const bool is_cos = ((aidx & 1) == 0);
        const long long f = common.base + l * nabasis + aidx;

        const T eij_c = (coord == 0) ? common.eij0 : ((coord == 1) ? common.eij1 : common.eij2);
        const T eik_c = (coord == 0) ? common.eik0 : ((coord == 1) ? common.eik1 : common.eik2);

        if (atom_sel == 0) {
            const T dr = d_rad_l * (eij_c + eik_c);
            const T dir = is_cos ? common.dcos_i[coord] : common.gperp_i[coord];
            const T value =
                dang_s * dir + ang * (dr * common.atm_decay + rad_l * common.atm_dec_i[coord]);
            atomicAdd(&grad[grad_base + (f * max_atoms + i) * 3 + coord], value);
        } else if (atom_sel == 1) {
            const T dr = -d_rad_l * eij_c;
            const T dir = is_cos ? common.dcos_j[coord] : common.gperp_j[coord];
            const T value =
                dang_s * dir + ang * (dr * common.atm_decay + rad_l * common.atm_dec_j[coord]);
            atomicAdd(&grad[grad_base + (f * max_atoms + j) * 3 + coord], value);
        } else {
            const T dr = -d_rad_l * eik_c;
            const T dir = is_cos ? common.dcos_k[coord] : common.gperp_k[coord];
            const T value =
                dang_s * dir + ang * (dr * common.atm_decay + rad_l * common.atm_dec_k[coord]);
            atomicAdd(&grad[grad_base + (f * max_atoms + k) * 3 + coord], value);
        }
    }
}

// ===========================================================================
// Host helpers
// ===========================================================================

// Small host-built constant tables (basis grids, angular weights), uploaded once per
// (contents, dtype, device) and reused, so later calls copy nothing host->device and are
// CUDA-graph capturable. Deliberately leaked: freeing CUDA memory from a static
// destructor at interpreter exit can run after the driver has shut down.
template <class T>
at::Tensor device_constant(
    const std::vector<T> &h, at::ScalarType dtype, const at::Device &device
) {
    using Key = std::tuple<int, int, std::string>;
    static auto *mu = new std::mutex();
    static auto *cache = new std::map<Key, at::Tensor>();
    Key key{
        static_cast<int>(device.index()),
        static_cast<int>(dtype),
        std::string(reinterpret_cast<const char *>(h.data()), h.size() * sizeof(T))
    };
    std::lock_guard<std::mutex> lock(*mu);
    auto it = cache->find(key);
    if (it != cache->end()) return it->second;
    auto d = torch::from_blob(const_cast<T *>(h.data()), {static_cast<int64_t>(h.size())}, dtype)
                 .to(device)
                 .contiguous();
    cache->emplace(std::move(key), d);
    return d;
}

struct BasisTables {
    at::Tensor d_log_Rs2;
    at::Tensor d_inv_Rs2;
    at::Tensor d_Rs3;
    at::Tensor d_ang_w;
};

template <typename T>
BasisTables build_basis_tables(
    int nbasis2, int nbasis3, int n_harm, double rcut, double acut, double zeta,
    const at::Device &device
) {
    const at::ScalarType st = std::is_same_v<T, double> ? torch::kFloat64 : torch::kFloat32;

    std::vector<T> h_log_Rs2(nbasis2), h_inv_Rs2(nbasis2);
    for (int i = 1; i <= nbasis2; ++i) {
        const double r = rcut * static_cast<double>(i) / static_cast<double>(nbasis2);
        h_log_Rs2[i - 1] = static_cast<T>(std::log(r));
        h_inv_Rs2[i - 1] = static_cast<T>(1.0 / r);
    }

    std::vector<T> h_Rs3(nbasis3);
    for (int i = 1; i <= nbasis3; ++i) {
        h_Rs3[i - 1] = static_cast<T>(acut * static_cast<double>(i) / static_cast<double>(nbasis3));
    }

    std::vector<T> h_ang_w(n_harm);
    for (int l = 0; l < n_harm; ++l) {
        const double tv = zeta * static_cast<double>(2 * l + 1);
        h_ang_w[l] = static_cast<T>(2.0 * std::exp(-0.5 * tv * tv));
    }

    return {
        device_constant(h_log_Rs2, st, device),
        device_constant(h_inv_Rs2, st, device),
        device_constant(h_Rs3, st, device),
        device_constant(h_ang_w, st, device),
    };
}

void validate_common_inputs(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier
) {
    TORCH_CHECK_VALUE(
        coords.is_cuda() &&
            (coords.scalar_type() == torch::kFloat32 || coords.scalar_type() == torch::kFloat64),
        "coords must be float32 or float64 CUDA"
    );
    TORCH_CHECK_VALUE(coords.is_contiguous(), "coords must be contiguous");
    TORCH_CHECK_VALUE(Q.is_cuda() && Q.scalar_type() == torch::kInt32, "Q must be int32 CUDA");
    TORCH_CHECK_VALUE(Q.is_contiguous(), "Q must be contiguous");
    TORCH_CHECK_VALUE(N.is_cuda() && N.scalar_type() == torch::kInt32, "N must be int32 CUDA");
    TORCH_CHECK_VALUE(N.is_contiguous(), "N must be contiguous");

    TORCH_CHECK_VALUE(coords.dim() == 3, "coords must be 3-D (nm, max_atoms, 3)");
    TORCH_CHECK_VALUE(Q.dim() == 2, "Q must be 2-D (nm, max_atoms)");
    TORCH_CHECK_VALUE(N.dim() == 1, "N must be 1-D (nm,)");
    TORCH_CHECK_VALUE(coords.size(2) == 3, "coords.size(2) must be 3");
    TORCH_CHECK_VALUE(nelements >= 1, "nelements must be >= 1");
    TORCH_CHECK_VALUE(nRs2 >= 1, "nRs2 must be >= 1");
    TORCH_CHECK_VALUE(nRs3 >= 1, "nRs3 must be >= 1");
    TORCH_CHECK_VALUE(nFourier >= 1, "nFourier must be >= 1");
    TORCH_CHECK_VALUE(
        nFourier * 2 <= MAX_NABASIS,
        "nFourier*2 must be <= ",
        MAX_NABASIS,
        " (increase MAX_NABASIS to support larger values)"
    );

    const int64_t nm = coords.size(0);
    const int64_t max_atoms = coords.size(1);
    TORCH_CHECK_VALUE(Q.size(0) == nm, "Q.size(0) must equal nm");
    TORCH_CHECK_VALUE(Q.size(1) == max_atoms, "Q.size(1) must equal max_atoms");
    TORCH_CHECK_VALUE(N.size(0) == nm, "N.size(0) must equal nm");
}

template <typename T>
torch::Tensor generate_impl(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic
) {
    const int nm = (int)coords.size(0);
    const int max_atoms = (int)coords.size(1);
    const int n_harm = nFourier;
    const int nabasis = 2 * nFourier;
    const int nbasis2 = nRs2;
    const int nbasis3 = nRs3;
    const int n_pairs_sym = nelements * (nelements + 1) / 2;
    const int rep_size = nelements * nbasis2 + n_pairs_sym * nbasis3 * nabasis;

    BasisTables tables =
        build_basis_tables<T>(nbasis2, nbasis3, n_harm, rcut, acut, zeta, coords.device());

    auto out = torch::empty({nm, max_atoms, rep_size}, coords.options());

    const int smem_bytes =
        (max_atoms * 3 + rep_size) * (int)sizeof(T) + max_atoms * (int)sizeof(int);
    const int dev = (int)coords.get_device();
    TORCH_CHECK_VALUE(
        smem_bytes <= shared_mem_per_block_cached(dev),
        "Shared memory required (",
        smem_bytes,
        " bytes) exceeds device limit (",
        shared_mem_per_block_cached(dev),
        " bytes). Reduce max_atoms or rep_size."
    );

    const int grid = nm * max_atoms;
    const dim3 block = deterministic ? dim3(1, 1) : dim3(BLOCK_X, BLOCK_Y);

    fchl19_forward_kernel<T><<<grid, block, smem_bytes, kf::cuda::current_stream()>>>(
        coords.data_ptr<T>(),
        Q.data_ptr<int>(),
        N.data_ptr<int>(),
        out.data_ptr<T>(),
        tables.d_log_Rs2.data_ptr<T>(),
        tables.d_inv_Rs2.data_ptr<T>(),
        tables.d_Rs3.data_ptr<T>(),
        tables.d_ang_w.data_ptr<T>(),
        nm,
        max_atoms,
        rep_size,
        nelements,
        nbasis2,
        nbasis3,
        nabasis,
        n_harm,
        static_cast<T>(eta2),
        static_cast<T>(eta3),
        static_cast<T>(rcut),
        static_cast<T>(acut),
        static_cast<T>(two_body_decay),
        static_cast<T>(three_body_decay),
        static_cast<T>(three_body_weight_norm)
    );
    KF_CUDA_LAUNCH_CHECK();
    return out;
}

template <typename T>
std::tuple<torch::Tensor, torch::Tensor> generate_with_gradients_impl(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic
) {
    const int nm = (int)coords.size(0);
    const int max_atoms = (int)coords.size(1);
    const int n_harm = nFourier;
    const int nabasis = 2 * nFourier;
    const int nbasis2 = nRs2;
    const int nbasis3 = nRs3;
    const int n_pairs_sym = nelements * (nelements + 1) / 2;
    const int rep_size = nelements * nbasis2 + n_pairs_sym * nbasis3 * nabasis;

    BasisTables tables =
        build_basis_tables<T>(nbasis2, nbasis3, n_harm, rcut, acut, zeta, coords.device());

    auto rep = torch::zeros({nm, max_atoms, rep_size}, coords.options());
    auto grad = torch::zeros({nm, max_atoms, rep_size, max_atoms, 3}, coords.options());

    const int smem_bytes =
        (max_atoms * 3 + rep_size) * (int)sizeof(T) + max_atoms * (int)sizeof(int);
    const int dev = (int)coords.get_device();
    TORCH_CHECK_VALUE(
        smem_bytes <= shared_mem_per_block_cached(dev),
        "Shared memory required (",
        smem_bytes,
        " bytes) exceeds device limit (",
        shared_mem_per_block_cached(dev),
        " bytes). Reduce max_atoms or rep_size."
    );

    const int grid = nm * max_atoms;
    const dim3 block = deterministic ? dim3(1, 1) : dim3(BLOCK_X, BLOCK_Y);
    fchl19_grad_kernel<T><<<grid, block, smem_bytes, kf::cuda::current_stream()>>>(
        coords.data_ptr<T>(),
        Q.data_ptr<int>(),
        N.data_ptr<int>(),
        rep.data_ptr<T>(),
        grad.data_ptr<T>(),
        tables.d_log_Rs2.data_ptr<T>(),
        tables.d_inv_Rs2.data_ptr<T>(),
        tables.d_Rs3.data_ptr<T>(),
        tables.d_ang_w.data_ptr<T>(),
        nm,
        max_atoms,
        rep_size,
        nelements,
        nbasis2,
        nbasis3,
        nabasis,
        n_harm,
        static_cast<T>(eta2),
        static_cast<T>(eta3),
        static_cast<T>(rcut),
        static_cast<T>(acut),
        static_cast<T>(two_body_decay),
        static_cast<T>(three_body_decay),
        static_cast<T>(three_body_weight_norm)
    );
    KF_CUDA_LAUNCH_CHECK();
    return std::make_tuple(rep, grad);
}

template <typename T>
std::tuple<torch::Tensor, torch::Tensor> generate_with_gradients_md_single_impl(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm
) {
    const int nm = (int)coords.size(0);
    const int max_atoms = (int)coords.size(1);
    const int n_harm = nFourier;
    const int nabasis = 2 * nFourier;
    const int nbasis2 = nRs2;
    const int nbasis3 = nRs3;
    const int n_pairs_sym = nelements * (nelements + 1) / 2;
    const int rep_size = nelements * nbasis2 + n_pairs_sym * nbasis3 * nabasis;

    BasisTables tables =
        build_basis_tables<T>(nbasis2, nbasis3, n_harm, rcut, acut, zeta, coords.device());

    auto rep = torch::zeros({nm, max_atoms, rep_size}, coords.options());
    auto grad = torch::zeros({nm, max_atoms, rep_size, max_atoms, 3}, coords.options());

    const int natoms = N[0].item<int>();
    const int smem_bytes = max_atoms * 3 * (int)sizeof(T) + max_atoms * (int)sizeof(int);
    const int dev = (int)coords.get_device();
    TORCH_CHECK_VALUE(
        smem_bytes <= shared_mem_per_block_cached(dev),
        "Shared memory required (",
        smem_bytes,
        " bytes) exceeds device limit (",
        shared_mem_per_block_cached(dev),
        " bytes). Reduce max_atoms."
    );

    if (natoms > 1) {
        dim3 grid_two((unsigned int)natoms, (unsigned int)natoms, 1U);
        fchl19_md_single_two_body_grad_kernel<T>
            <<<grid_two, MD_TWO_BODY_BLOCK, smem_bytes, kf::cuda::current_stream()>>>(
                coords.data_ptr<T>(),
                Q.data_ptr<int>(),
                N.data_ptr<int>(),
                rep.data_ptr<T>(),
                grad.data_ptr<T>(),
                tables.d_log_Rs2.data_ptr<T>(),
                tables.d_inv_Rs2.data_ptr<T>(),
                max_atoms,
                rep_size,
                nbasis2,
                static_cast<T>(eta2),
                static_cast<T>(rcut),
                static_cast<T>(two_body_decay)
            );
        KF_CUDA_LAUNCH_CHECK();

        dim3 grid_three((unsigned int)natoms, (unsigned int)natoms, (unsigned int)natoms);
        fchl19_md_single_three_body_grad_kernel<T>
            <<<grid_three, MD_THREE_BODY_BLOCK, smem_bytes, kf::cuda::current_stream()>>>(
                coords.data_ptr<T>(),
                Q.data_ptr<int>(),
                N.data_ptr<int>(),
                rep.data_ptr<T>(),
                grad.data_ptr<T>(),
                tables.d_Rs3.data_ptr<T>(),
                tables.d_ang_w.data_ptr<T>(),
                max_atoms,
                rep_size,
                nelements,
                nbasis2,
                nbasis3,
                nabasis,
                n_harm,
                static_cast<T>(eta3),
                static_cast<T>(acut),
                static_cast<T>(three_body_decay),
                static_cast<T>(three_body_weight_norm)
            );
        KF_CUDA_LAUNCH_CHECK();
    }

    return std::make_tuple(rep, grad);
}

}  // namespace

namespace kf::cuda {
namespace fchl19 {

torch::Tensor generate(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic
) {
    validate_common_inputs(coords, Q, N, nelements, nRs2, nRs3, nFourier);
    if (coords.scalar_type() == torch::kFloat64) {
        return generate_impl<double>(
            coords,
            Q,
            N,
            nelements,
            nRs2,
            nRs3,
            nFourier,
            eta2,
            eta3,
            zeta,
            rcut,
            acut,
            two_body_decay,
            three_body_decay,
            three_body_weight_norm,
            deterministic
        );
    }
    return generate_impl<float>(
        coords,
        Q,
        N,
        nelements,
        nRs2,
        nRs3,
        nFourier,
        eta2,
        eta3,
        zeta,
        rcut,
        acut,
        two_body_decay,
        three_body_decay,
        three_body_weight_norm,
        deterministic
    );
}

std::tuple<torch::Tensor, torch::Tensor> generate_with_gradients(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic
) {
    validate_common_inputs(coords, Q, N, nelements, nRs2, nRs3, nFourier);
    if (coords.scalar_type() == torch::kFloat64) {
        return generate_with_gradients_impl<double>(
            coords,
            Q,
            N,
            nelements,
            nRs2,
            nRs3,
            nFourier,
            eta2,
            eta3,
            zeta,
            rcut,
            acut,
            two_body_decay,
            three_body_decay,
            three_body_weight_norm,
            deterministic
        );
    }
    return generate_with_gradients_impl<float>(
        coords,
        Q,
        N,
        nelements,
        nRs2,
        nRs3,
        nFourier,
        eta2,
        eta3,
        zeta,
        rcut,
        acut,
        two_body_decay,
        three_body_decay,
        three_body_weight_norm,
        deterministic
    );
}

std::tuple<torch::Tensor, torch::Tensor> generate_with_gradients_md_single(
    const torch::Tensor &coords, const torch::Tensor &Q, const torch::Tensor &N, int nelements,
    int nRs2, int nRs3, int nFourier, double eta2, double eta3, double zeta, double rcut,
    double acut, double two_body_decay, double three_body_decay, double three_body_weight_norm,
    bool deterministic
) {
    TORCH_CHECK_VALUE(!deterministic, "MD single gradient path only supports deterministic=False");
    validate_common_inputs(coords, Q, N, nelements, nRs2, nRs3, nFourier);
    TORCH_CHECK_VALUE(coords.size(0) == 1, "MD single gradient path requires nm == 1");
    if (coords.scalar_type() == torch::kFloat64) {
        return generate_with_gradients_md_single_impl<double>(
            coords,
            Q,
            N,
            nelements,
            nRs2,
            nRs3,
            nFourier,
            eta2,
            eta3,
            zeta,
            rcut,
            acut,
            two_body_decay,
            three_body_decay,
            three_body_weight_norm
        );
    }
    return generate_with_gradients_md_single_impl<float>(
        coords,
        Q,
        N,
        nelements,
        nRs2,
        nRs3,
        nFourier,
        eta2,
        eta3,
        zeta,
        rcut,
        acut,
        two_body_decay,
        three_body_decay,
        three_body_weight_norm
    );
}

}  // namespace fchl19
}  // namespace kf::cuda
