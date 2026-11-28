// C++ standard library
#include <cstring>
#include <stdexcept>
#include <vector>

// OpenMP
#ifdef _OPENMP
    #include <omp.h>
#endif

// RFP index helper
#include "common/rfp_index.hpp"

// Third-party libraries
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// Project headers
#include "bindings/cpu/fchl18_common.hpp"
#include "core/kernels/fchl18_kernel.hpp"

// New kernel implementations
#include "bindings/cpu/fchl18_full.hpp"
#include "bindings/cpu/fchl18_hessian.hpp"
#include "bindings/cpu/fchl18_jacobian.hpp"
#include "bindings/cpu/fchl18_scalar.hpp"

namespace py = pybind11;

static_assert(sizeof(int) == sizeof(int32_t), "int must be 32-bit for zero-copy int32 arrays");

static inline const int *i32_data(
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &arr
) {
    return reinterpret_cast<const int *>(arr.data());
}

// ---------------------------------------------------------------------------
// kernel_gaussian: asymmetric (nm1, nm2) kernel matrix
//
// x1, x2    : (nm, max_size, 5, max_size) float64
// n1, n2    : (nm,) int32 — number of real atoms
// nn1, nn2  : (nm, max_size) int32 — neighbour counts per atom
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_py(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x1,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x2,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n1,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n2,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn1,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn2, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    if (x1.ndim() != 4) throw std::invalid_argument("X1 must be 4-D");
    if (x2.ndim() != 4) throw std::invalid_argument("X2 must be 4-D");
    if (x1.shape(2) != 5) throw std::invalid_argument("X1 dim 2 must be 5");
    if (x2.shape(2) != 5) throw std::invalid_argument("X2 dim 2 must be 5");

    const int nm1 = static_cast<int>(x1.shape(0));
    const int max_size1 = static_cast<int>(x1.shape(1));
    const int nm2 = static_cast<int>(x2.shape(0));
    const int max_size2 = static_cast<int>(x2.shape(1));

    py::array_t<double> K({(py::ssize_t)nm1, (py::ssize_t)nm2});

    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian(
            x1.data(),
            x2.data(),
            i32_data(n1),
            i32_data(n2),
            i32_data(nn1),
            i32_data(nn2),
            nm1,
            nm2,
            max_size1,
            max_size2,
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
            K.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }

    return K;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_symm: symmetric (nm, nm) kernel matrix
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_symm_py(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    if (x.ndim() != 4) throw std::invalid_argument("X must be 4-D");
    if (x.shape(2) != 5) throw std::invalid_argument("X dim 2 must be 5");

    const int nm = static_cast<int>(x.shape(0));
    const int max_size = static_cast<int>(x.shape(1));

    py::array_t<double> K({(py::ssize_t)nm, (py::ssize_t)nm});

    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian_symm(
            x.data(),
            i32_data(n),
            i32_data(nn),
            nm,
            max_size,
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
            K.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }

    return K;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_gradient: dK[A,b]/dR_A[alpha,mu]
//
// coords_A : (n_atoms_A, 3) float64 — Cartesian coordinates of query molecule A
// z_A      : (n_atoms_A,)   int32   — nuclear charges of A
// x2       : (nm2, max_size2, 5, max_size2) float64
// n2       : (nm2,)          int32
// nn2      : (nm2, max_size2) int32
//
// Returns ndarray shape (n_atoms_A, 3, nm2), float64
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_gradient_py(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &coords_A,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &z_A,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x2,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n2,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn2, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    // Validate coords_A
    if (coords_A.ndim() != 2 || coords_A.shape(1) != 3)
        throw std::invalid_argument("coords_A must have shape (n_atoms_A, 3)");
    if (z_A.ndim() != 1 || z_A.shape(0) != coords_A.shape(0))
        throw std::invalid_argument("z_A must have shape (n_atoms_A,)");
    if (x2.ndim() != 4) throw std::invalid_argument("X2 must be 4-D");
    if (x2.shape(2) != 5) throw std::invalid_argument("X2 dim 2 must be 5");

    const int n_atoms_A = static_cast<int>(coords_A.shape(0));
    const int nm2 = static_cast<int>(x2.shape(0));
    const int max_size2 = static_cast<int>(x2.shape(1));

    py::array_t<double> grad({(py::ssize_t)n_atoms_A, (py::ssize_t)3, (py::ssize_t)nm2});

    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian_gradient(
            coords_A.data(),
            i32_data(z_A),
            x2.data(),
            i32_data(n2),
            i32_data(nn2),
            n_atoms_A,
            nm2,
            max_size2,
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
            grad.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }

    return grad;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_hessian: d²K[A,B]/dR_A dR_B, contracted block matrix
//
// coords_A_list : list of nm_A arrays, each (n_atoms_i, 3), float64
// z_A_list      : list of nm_A arrays, each (n_atoms_i,),  int32
// coords_B_list : list of nm_B arrays, each (n_atoms_j, 3), float64
// z_B_list      : list of nm_B arrays, each (n_atoms_j,),  int32
//
// Returns ndarray shape (D_A, D_B) where D_i = sum_mol n_atoms_i * 3.
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_hessian_py(
    const py::list &coords_A_list, const py::list &z_A_list, const py::list &coords_B_list,
    const py::list &z_B_list, double sigma, double two_body_scaling, double two_body_width,
    double two_body_power, double three_body_scaling, double three_body_width,
    double three_body_power, double cut_start, double cut_distance, int fourier_order, bool use_atm,
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    const int nm_A = static_cast<int>(coords_A_list.size());
    const int nm_B = static_cast<int>(coords_B_list.size());

    if (static_cast<int>(z_A_list.size()) != nm_A)
        throw std::invalid_argument("coords_A_list and z_A_list must have the same length");
    if (static_cast<int>(coords_B_list.size()) != nm_B)
        throw std::invalid_argument("coords_B_list and z_B_list must have the same length");
    if (static_cast<int>(z_B_list.size()) != nm_B)
        throw std::invalid_argument("coords_B_list and z_B_list must have the same length");

    // Parse molecules using shared helper
    std::vector<kf::fchl18::MolData> mols_A(nm_A), mols_B(nm_B);
    for (int a = 0; a < nm_A; ++a)
        mols_A[a] = kf::fchl18::parse_mol(coords_A_list[a], z_A_list[a]);
    for (int b = 0; b < nm_B; ++b)
        mols_B[b] = kf::fchl18::parse_mol(coords_B_list[b], z_B_list[b]);

    // Compute offsets
    std::vector<int> row_offset(nm_A + 1, 0);
    for (int a = 0; a < nm_A; ++a)
        row_offset[a + 1] = row_offset[a] + mols_A[a].n_atoms * 3;
    const int D_A = row_offset[nm_A];

    std::vector<int> col_offset(nm_B + 1, 0);
    for (int b = 0; b < nm_B; ++b)
        col_offset[b + 1] = col_offset[b] + mols_B[b].n_atoms * 3;
    const int D_B = col_offset[nm_B];

    // Allocate output (D_A, D_B), zero-initialised
    py::array_t<double> H({(py::ssize_t)D_A, (py::ssize_t)D_B});
    std::memset(H.mutable_data(), 0, sizeof(double) * D_A * D_B);

    {
        py::gil_scoped_release release;

#pragma omp parallel for collapse(2) schedule(dynamic)
        for (int a = 0; a < nm_A; ++a) {
            for (int b = 0; b < nm_B; ++b) {
                const kf::fchl18::MolData &ma = mols_A[a];
                const int na3A = ma.n_atoms * 3;
                const int r0 = row_offset[a];
                const kf::fchl18::MolData &mb = mols_B[b];
                const int na3B = mb.n_atoms * 3;
                const int c0 = col_offset[b];

                std::vector<double> block(static_cast<std::size_t>(na3A) * na3B, 0.0);

                kf::fchl18::kernel_gaussian_hessian(
                    ma.coords.data(),
                    ma.z.data(),
                    mb.coords.data(),
                    mb.z.data(),
                    ma.n_atoms,
                    mb.n_atoms,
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
                    block.data(),
                    use_alchemy,
                    alchemy_period_width,
                    alchemy_group_width
                );

                double *H_ptr = H.mutable_data();
                for (int amu = 0; amu < na3A; ++amu) {
                    const int row = r0 + amu;
                    for (int bnu = 0; bnu < na3B; ++bnu) {
                        H_ptr[row * D_B + (c0 + bnu)] =
                            block[static_cast<std::size_t>(amu) * na3B + bnu];
                    }
                }
            }
        }
    }

    return H;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_hessian_symm_rfp:
//   Symmetric force-force kernel in RFP (Rectangular Full Packed) format.
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_hessian_symm_rfp_py(
    const py::list &coords_list, const py::list &z_list, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    const int nm = static_cast<int>(coords_list.size());
    if (static_cast<int>(z_list.size()) != nm)
        throw std::invalid_argument("coords_list and z_list must have the same length");

    std::vector<kf::fchl18::MolData> mols(nm);
    for (int a = 0; a < nm; ++a)
        mols[a] = kf::fchl18::parse_mol(coords_list[a], z_list[a]);

    int D = 0;
    for (int a = 0; a < nm; ++a)
        D += mols[static_cast<std::size_t>(a)].n_atoms * 3;
    const std::size_t BIG = static_cast<std::size_t>(D);
    const std::size_t rfp_len = BIG * (BIG + 1) / 2;

    py::array_t<double> H_rfp(static_cast<py::ssize_t>(rfp_len));

    std::vector<std::vector<double>> coords_vecs(static_cast<std::size_t>(nm));
    std::vector<std::vector<int>> z_vecs(static_cast<std::size_t>(nm));
    for (int a = 0; a < nm; ++a) {
        coords_vecs[static_cast<std::size_t>(a)] = mols[static_cast<std::size_t>(a)].coords;
        z_vecs[static_cast<std::size_t>(a)] = mols[static_cast<std::size_t>(a)].z;
    }

    {
        py::gil_scoped_release release;
        kf::fchl18::hess_phase_reset();
        // Direct RFP write — no dense D×D temporary.
        kf::fchl18::kernel_gaussian_hessian_symm_rfp_blocks(
            coords_vecs,
            z_vecs,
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
            H_rfp.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
        kf::fchl18::hess_phase_report("hessian_symm_rfp");
    }

    return H_rfp;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_jacobian_t:
//   Jacobian-transpose kernel: K_jt[i, j*D+d] = dK(test_i, train_j)/dR_{train_j}[d]
//   Shape: (N_test, N_train * D)
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_jacobian_t_py(
    const py::list &coords_train_list, const py::list &z_train_list,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x_test,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n_test,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn_test, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    const int N_train = static_cast<int>(coords_train_list.size());
    if (static_cast<int>(z_train_list.size()) != N_train)
        throw std::invalid_argument("coords_train_list and z_train_list must have the same length");
    if (x_test.ndim() != 4 || x_test.shape(2) != 5)
        throw std::invalid_argument("X_test must be 4-D with shape (N_test, max_size, 5, max_size)"
        );
    if (N_train == 0) throw std::invalid_argument("kernel_gaussian_jacobian_t: empty training set");

    const int N_test = static_cast<int>(x_test.shape(0));
    const int max_size = static_cast<int>(x_test.shape(1));

    std::vector<std::vector<double>> coords_A(static_cast<std::size_t>(N_train));
    std::vector<std::vector<int>> z_A(static_cast<std::size_t>(N_train));
    int D_total = 0;
    for (int j = 0; j < N_train; ++j) {
        kf::fchl18::MolData mj = kf::fchl18::parse_mol(coords_train_list[j], z_train_list[j]);
        D_total += mj.n_atoms * 3;
        coords_A[static_cast<std::size_t>(j)] = std::move(mj.coords);
        z_A[static_cast<std::size_t>(j)] = std::move(mj.z);
    }

    // Output shape: (N_test, D_total)
    py::array_t<double> K_jt({(py::ssize_t)N_test, (py::ssize_t)D_total});

    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian_jacobian_t(
            coords_A,
            z_A,
            x_test.data(),
            i32_data(n_test),
            i32_data(nn_test),
            N_test,
            max_size,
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
            K_jt.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }

    return K_jt;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_hessian_matvec: F += H @ alpha_F
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_hessian_matvec_py(
    const py::list &coords_A_list, const py::list &z_A_list, const py::list &coords_B_list,
    const py::list &z_B_list, const py::array_t<double> &alpha_F, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    const int N_A = static_cast<int>(coords_A_list.size());
    const int N_B = static_cast<int>(coords_B_list.size());
    if (static_cast<int>(z_A_list.size()) != N_A || static_cast<int>(z_B_list.size()) != N_B)
        throw std::invalid_argument("coords/z list size mismatch");

    std::vector<std::vector<double>> coords_A(N_A), coords_B(N_B);
    std::vector<std::vector<int>> z_A(N_A), z_B(N_B);
    int D_A = 0, D_B = 0;
    for (int a = 0; a < N_A; ++a) {
        kf::fchl18::MolData m = kf::fchl18::parse_mol(coords_A_list[a], z_A_list[a]);
        D_A += m.n_atoms * 3;
        coords_A[a] = std::move(m.coords);
        z_A[a] = std::move(m.z);
    }
    for (int b = 0; b < N_B; ++b) {
        kf::fchl18::MolData m = kf::fchl18::parse_mol(coords_B_list[b], z_B_list[b]);
        D_B += m.n_atoms * 3;
        coords_B[b] = std::move(m.coords);
        z_B[b] = std::move(m.z);
    }
    if (alpha_F.ndim() != 1 || alpha_F.shape(0) != D_B)
        throw std::invalid_argument("alpha_F must have shape (D_B,)");

    py::array_t<double> F({(py::ssize_t)D_A});
    std::memset(F.mutable_data(), 0, sizeof(double) * D_A);
    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian_hessian_matvec(
            coords_A,
            z_A,
            coords_B,
            z_B,
            alpha_F.data(),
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
            F.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return F;
}

// ---------------------------------------------------------------------------
// kernel_gaussian_jacobian_t_matvec: E += J^T @ alpha_F
// ---------------------------------------------------------------------------
static py::array_t<double> kernel_gaussian_jacobian_t_matvec_py(
    const py::list &coords_train_list, const py::list &z_train_list,
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x_test,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n_test,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn_test,
    const py::array_t<double> &alpha_F, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    const int N_train = static_cast<int>(coords_train_list.size());
    if (static_cast<int>(z_train_list.size()) != N_train)
        throw std::invalid_argument("coords_train_list and z_train_list size mismatch");
    if (x_test.ndim() != 4 || x_test.shape(2) != 5)
        throw std::invalid_argument("X_test must be 4-D with shape (N_test, max_size, 5, max_size)"
        );

    const int N_test = static_cast<int>(x_test.shape(0));
    const int max_size = static_cast<int>(x_test.shape(1));

    std::vector<std::vector<double>> coords_B(N_train);
    std::vector<std::vector<int>> z_B(N_train);
    int D_B = 0;
    for (int j = 0; j < N_train; ++j) {
        kf::fchl18::MolData m = kf::fchl18::parse_mol(coords_train_list[j], z_train_list[j]);
        D_B += m.n_atoms * 3;
        coords_B[j] = std::move(m.coords);
        z_B[j] = std::move(m.z);
    }
    if (alpha_F.ndim() != 1 || alpha_F.shape(0) != D_B)
        throw std::invalid_argument("alpha_F must have shape (D_B,)");

    py::array_t<double> E({(py::ssize_t)N_test});
    std::memset(E.mutable_data(), 0, sizeof(double) * N_test);

    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian_jacobian_t_matvec(
            coords_B,
            z_B,
            x_test.data(),
            i32_data(n_test),
            i32_data(nn_test),
            N_test,
            max_size,
            alpha_F.data(),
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
            E.mutable_data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return E;
}

// ---------------------------------------------------------------------------
// Module definition
// ---------------------------------------------------------------------------
PYBIND11_MODULE(fchl18_kernel, m) {
    m.doc() = "FCHL18 Gaussian kernel functions";

    const char *kg_doc = R"pbdoc(
Compute the FCHL18 Gaussian kernel matrix K[a, b] between two sets of molecules.

Parameters
----------
X1, X2 : ndarray, shape (nm, max_size, 5, max_size), float64
    Representations from fchl18_repr.generate().
N1, N2 : ndarray, shape (nm,), int32
NN1, NN2 : ndarray, shape (nm, max_size), int32
sigma : float

Returns
-------
ndarray, shape (nm1, nm2), float64
)pbdoc";

    m.def(
        "kernel_gaussian",
        &kernel_gaussian_py,
        py::arg("X1"),
        py::arg("X2"),
        py::arg("N1"),
        py::arg("N2"),
        py::arg("NN1"),
        py::arg("NN2"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 0.5,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        kg_doc
    );

    m.def(
        "kernel_gaussian_symm",
        &kernel_gaussian_symm_py,
        py::arg("X"),
        py::arg("N"),
        py::arg("NN"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 0.5,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        "Compute the symmetric FCHL18 Gaussian kernel matrix K[a, b] = K[b, a]."
    );

    m.def(
        "kernel_gaussian_gradient",
        &kernel_gaussian_gradient_py,
        py::arg("coords_A"),
        py::arg("Z_A"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 0.5,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        "Compute dK[A,b]/dR_A[alpha,mu]. Returns shape (n_atoms_A, 3, nm2)."
    );

    m.def(
        "kernel_gaussian_hessian",
        &kernel_gaussian_hessian_py,
        py::arg("coords_A_list"),
        py::arg("Z_A_list"),
        py::arg("coords_B_list"),
        py::arg("Z_B_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        "Compute d²K[A,B]/dR_A dR_B. Returns shape (D_A, D_B)."
    );

    m.def(
        "kernel_gaussian_hessian_symm_rfp",
        &kernel_gaussian_hessian_symm_rfp_py,
        py::arg("coords_list"),
        py::arg("Z_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        "Compute symmetric Hessian kernel in RFP format. Output length N*D*(N*D+1)//2."
    );

    m.def(
        "kernel_gaussian_jacobian_t",
        &kernel_gaussian_jacobian_t_py,
        py::arg("coords_train_list"),
        py::arg("Z_train_list"),
        py::arg("X_test"),
        py::arg("N_test"),
        py::arg("NN_test"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 0.5,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the FCHL18 Jacobian-transpose kernel for energy prediction from force coefficients.

K_jt[i, col_offset[j] + d] = dK(test_i, train_j) / dR_{train_j}[d]

Shape: (N_test, D_total) where D_total = sum_j n_atoms_j * 3.
For homogeneous training sets (all same atom count), D_total = N_train * D.

Given force KRR coefficients alpha (shape D_total) solved from the Hessian kernel,
energy predictions are:

    E_pred = K_jt @ alpha       (shape N_test,)

Parameters
----------
coords_train_list : list of ndarray, each shape (n_atoms_j, 3), float64
    Cartesian coordinates of the N_train training molecules.
Z_train_list : list of ndarray, each shape (n_atoms_j,), int32
    Nuclear charges of the training molecules.
X_test : ndarray, shape (N_test, max_size, 5, max_size), float64
    Pre-computed FCHL18 representations of the test molecules.
N_test : ndarray, shape (N_test,), int32
NN_test : ndarray, shape (N_test, max_size), int32
sigma : float

Returns
-------
ndarray, shape (N_test, D_total), float64
    K_jt[i, col_offset[j]+d] = dK(test_i, train_j) / dR_{train_j}[d]
)pbdoc"
    );

    // ---- New kernels ----

    m.def(
        "kernel_gaussian_symm_rfp",
        &kernel_gaussian_symm_rfp_py,
        py::arg("coords_list"),
        py::arg("Z_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 0.5,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the symmetric FCHL18 scalar kernel in RFP (Rectangular Full Packed) format.

Takes raw Cartesian coordinates and nuclear charges; generates representations internally.
Equivalent to kernel_gaussian_symm but packed into upper-triangle RFP format for use
with cho_solve_rfp.

Parameters
----------
coords_list : list of ndarray, each shape (n_atoms_i, 3), float64
Z_list : list of ndarray, each shape (n_atoms_i,), int32
sigma : float
(remaining hyperparameters same as kernel_gaussian)

Returns
-------
ndarray, shape (N*(N+1)//2,), float64
    Upper-triangle RFP-packed scalar kernel (TRANSR='N', UPLO='U').
)pbdoc"
    );

    m.def(
        "kernel_gaussian_jacobian",
        &kernel_gaussian_jacobian_py,
        py::arg("coords_A_list"),
        py::arg("Z_A_list"),
        py::arg("X2"),
        py::arg("N2"),
        py::arg("NN2"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 0.5,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the FCHL18 Jacobian kernel dK/dR_A.

J[row, b] = dK(A_i, B_b) / dR_{A_i}[flat_coord]
where row = row_offset_i + atom_alpha*3 + mu.

Parameters
----------
coords_A_list : list of ndarray, each shape (n_atoms_i, 3), float64
    Raw Cartesian coordinates for query molecules.
Z_A_list : list of ndarray, each shape (n_atoms_i,), int32
    Nuclear charges for query molecules.
X2 : ndarray, shape (N_B, max_size, 5, max_size), float64
    Pre-computed FCHL18 representations of training molecules B.
N2 : ndarray, shape (N_B,), int32
NN2 : ndarray, shape (N_B, max_size), int32
sigma : float

Returns
-------
ndarray, shape (D_A, N_B), float64
    D_A = sum_i n_atoms_i * 3
)pbdoc"
    );

    m.def(
        "kernel_gaussian_hessian_symm",
        &kernel_gaussian_hessian_symm_py,
        py::arg("coords_list"),
        py::arg("Z_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the symmetric FCHL18 Hessian kernel (full matrix).

Equivalent to kernel_gaussian_hessian(mols, mols, ...) but exploits symmetry:
only lower triangle of molecule blocks is computed, then mirrored.

Parameters
----------
coords_list : list of ndarray, each shape (n_atoms_i, 3), float64
Z_list : list of ndarray, each shape (n_atoms_i,), int32
sigma : float
cut_start : float, default 1.0
use_atm : bool, default False
use_alchemy : bool, default False
alchemy_period_width : float, default 1.6
alchemy_group_width : float, default 1.6

Returns
-------
ndarray, shape (D, D), float64
    D = sum_i n_atoms_i * 3.  Full symmetric matrix.
)pbdoc"
    );

    m.def(
        "kernel_gaussian_full",
        &kernel_gaussian_full_py,
        py::arg("coords_A_list"),
        py::arg("Z_A_list"),
        py::arg("coords_B_list"),
        py::arg("Z_B_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the full combined energy+force FCHL18 kernel (asymmetric).

Shape: (N_A*(1+D_A), N_B*(1+D_B)) where D_i = sum_mol n_atoms_i * 3.

Block layout:
  [0:N_A,  0:N_B ]  scalar   K[a,b]
  [0:N_A,  N_B:  ]  jac_t    dK/dR_B
  [N_A:,   0:N_B ]  jac      dK/dR_A
  [N_A:,   N_B:  ]  hessian  d²K/dR_A dR_B

Parameters
----------
coords_A_list, Z_A_list : N_A query molecules (raw coords + charges)
coords_B_list, Z_B_list : N_B training molecules
sigma : float
cut_start : float, default 1.0
use_atm : bool, default False
use_alchemy : bool, default False
alchemy_period_width : float, default 1.6
alchemy_group_width : float, default 1.6

Returns
-------
ndarray, shape (N_A+D_A_total, N_B+D_B_total), float64
)pbdoc"
    );

    m.def(
        "kernel_gaussian_full_symm",
        &kernel_gaussian_full_symm_py,
        py::arg("coords_list"),
        py::arg("Z_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the full combined energy+force FCHL18 kernel (symmetric training set).

Shape: (N*(1+D), N*(1+D)) where D = sum_i n_atoms_i * 3. Full matrix filled.

Parameters
----------
coords_list, Z_list : N training molecules
sigma : float
cut_start : float, default 1.0
use_atm : bool, default False
use_alchemy : bool, default False
alchemy_period_width : float, default 1.6
alchemy_group_width : float, default 1.6

Returns
-------
ndarray, shape (N+D, N+D), float64
)pbdoc"
    );

    m.def(
        "kernel_gaussian_full_symm_rfp",
        &kernel_gaussian_full_symm_rfp_py,
        py::arg("coords_list"),
        py::arg("Z_list"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute the full combined energy+force FCHL18 kernel (symmetric, RFP format).

Output length = BIG*(BIG+1)//2 where BIG = N + D.
Compatible with cho_solve_rfp.

Parameters
----------
coords_list, Z_list : N training molecules
sigma : float
cut_start : float, default 1.0
use_atm : bool, default False
use_alchemy : bool, default False
alchemy_period_width : float, default 1.6
alchemy_group_width : float, default 1.6

Returns
-------
ndarray, shape (BIG*(BIG+1)//2,), float64
    Upper-triangle RFP-packed full kernel.
)pbdoc"
    );

    m.def(
        "kernel_gaussian_full_matvec",
        &kernel_gaussian_full_matvec_py,
        py::arg("coords_A_list"),
        py::arg("Z_A_list"),
        py::arg("coords_B_list"),
        py::arg("Z_B_list"),
        py::arg("alpha_E"),
        py::arg("alpha_F"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("compute_energy") = true,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Contracted energy+force inference without materialising the full kernel matrix.

Returns (E, F_block) where E has shape (N_A,) and F_block has shape (D_A,)
matching ``K_full @ [alpha_E; alpha_F]`` with the same block layout as
``kernel_gaussian_full``.  Pass ``compute_energy=False`` to skip energy terms.
)pbdoc"
    );

    m.def(
        "kernel_gaussian_hessian_matvec",
        &kernel_gaussian_hessian_matvec_py,
        py::arg("coords_A_list"),
        py::arg("Z_A_list"),
        py::arg("coords_B_list"),
        py::arg("Z_B_list"),
        py::arg("alpha_F"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute F = H @ alpha_F without materialising the Hessian matrix.

Returns ndarray of shape (D_A,) where D_A = sum_i n_atoms_i * 3 for query molecules.
)pbdoc"
    );

    m.def(
        "kernel_gaussian_jacobian_t_matvec",
        &kernel_gaussian_jacobian_t_matvec_py,
        py::arg("coords_train_list"),
        py::arg("Z_train_list"),
        py::arg("X_test"),
        py::arg("N_test"),
        py::arg("NN_test"),
        py::arg("alpha_F"),
        py::arg("sigma"),
        py::arg("two_body_scaling") = 2.0,
        py::arg("two_body_width") = 0.1,
        py::arg("two_body_power") = 6.0,
        py::arg("three_body_scaling") = 2.0,
        py::arg("three_body_width") = 3.0,
        py::arg("three_body_power") = 3.0,
        py::arg("cut_start") = 1.0,
        py::arg("cut_distance") = 1e6,
        py::arg("fourier_order") = 1,
        py::arg("use_atm") = false,
        py::arg("use_alchemy") = false,
        py::arg("alchemy_period_width") = 1.6,
        py::arg("alchemy_group_width") = 1.6,
        R"pbdoc(
Compute E = J^T @ alpha_F without materialising the Jacobian-transpose block.

Returns ndarray of shape (N_test,).
)pbdoc"
    );
}
