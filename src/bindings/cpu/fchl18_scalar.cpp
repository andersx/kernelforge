// FCHL18 scalar kernel — RFP variant
//
// kernel_gaussian_symm_rfp: takes raw coords+charges lists, generates FCHL18
// representations internally, computes the symmetric scalar kernel packed into
// RFP format.  Output length = N*(N+1)/2, compatible with cho_solve_rfp.

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
    #include <omp.h>
#endif

#include "bindings/cpu/fchl18_common.hpp"
#include "common/rfp_index.hpp"
#include "core/kernels/fchl18_kernel.hpp"
#include "core/representations/fchl18_repr.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// kernel_symm_rfp: symmetric (nm, nm) kernel of precomputed FCHL18 representations,
// written directly into RFP storage (TRANSR='N', UPLO='U'; no nm x nm temporary).
// ---------------------------------------------------------------------------
py::array_t<double> kernel_gaussian_symm_rfp_py(
    const py::array_t<double, py::array::c_style | py::array::forcecast> &x,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &n,
    const py::array_t<int32_t, py::array::c_style | py::array::forcecast> &nn, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    if (x.ndim() != 4 || x.shape(2) != 5)
        throw std::invalid_argument("X must have shape (n, max_size, 5, max_size)");
    const int nm = static_cast<int>(x.shape(0));
    const int max_size = static_cast<int>(x.shape(1));
    if (n.ndim() != 1 || n.shape(0) != nm) throw std::invalid_argument("N must have shape (n,)");
    if (nn.ndim() != 2 || nn.shape(0) != nm || nn.shape(1) != max_size)
        throw std::invalid_argument("NN must have shape (n, max_size)");

    const std::size_t N = static_cast<std::size_t>(nm);
    py::array_t<double> K_rfp(static_cast<py::ssize_t>(N * (N + 1) / 2));
    double *out = K_rfp.mutable_data();
    {
        py::gil_scoped_release release;
        kf::fchl18::kernel_gaussian_symm_rfp_core(
            x.data(),
            reinterpret_cast<const int *>(n.data()),
            reinterpret_cast<const int *>(nn.data()),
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
            out,
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );
    }
    return K_rfp;
}
