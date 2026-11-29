// kernelforge._ext.fchl19_repr — FCHL19 (FCHL-ACSF) atomic descriptors and Jacobians.
//
// The default basis (two_body_type="log_normal", three_body_type="odd_fourier_rbar",
// no split-r terms) runs the optimised implementation in fchl19_repr.cpp; any other
// basis choice runs the general implementation in fchl19_variants.cpp. Both produce
// identical results for the default basis (verified to machine precision).

#include "core/representations/fchl19_repr.hpp"

#include "bindings/cpu/binding_utils.hpp"
#include "core/representations/fchl19_variants.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/stl.h>

namespace py = pybind11;
using kf::bindings::DArray;
using kf::bindings::IArray;

namespace {

namespace var = kf::fchl19::variants;

struct Params {
    std::vector<int> elements;
    int nRs2, nRs3, nFourier;
    double eta2, eta3, zeta, rcut, acut, two_body_decay, three_body_decay, three_body_weight;
    std::string two_body_type, three_body_type;
    int nRs3_minus, nCosine;
    double eta3_minus;

    bool default_basis() const {
        return two_body_type == "log_normal" && three_body_type == "odd_fourier_rbar" &&
               nRs3_minus == 0;
    }
    int nabasis() const {
        if (three_body_type == "odd_fourier_rbar" || three_body_type == "odd_fourier_split_r")
            return 2 * nFourier;
        return nCosine > 0 ? nCosine : 2 * nFourier;
    }
    void validate() const {
        kf::bindings::require(!elements.empty(), "elements must not be empty");
        kf::bindings::require(nRs2 > 0 && nRs3 > 0, "nRs2 and nRs3 must be > 0");
        kf::bindings::require(nFourier >= 1, "nFourier must be >= 1");
        kf::bindings::require(nRs3_minus >= 0 && nCosine >= 0, "nRs3_minus, nCosine must be >= 0");
        kf::bindings::check_positive(rcut, "rcut");
        kf::bindings::check_positive(acut, "acut");
    }
};

std::vector<double> linspace_tail(int n, double top) {  // linspace(0, top, n + 1)[1:]
    std::vector<double> v;
    v.reserve(static_cast<std::size_t>(n));
    for (int i = 1; i <= n; ++i)
        v.push_back(top * double(i) / double(n));
    return v;
}

std::size_t rep_size(const Params &p) {
    if (p.default_basis()) {
        return kf::fchl19::compute_rep_size(
            p.elements.size(),
            std::size_t(p.nRs2),
            std::size_t(p.nRs3),
            std::size_t(2 * p.nFourier)
        );
    }
    return var::compute_rep_size(
        p.elements.size(),
        std::size_t(p.nRs2),
        std::size_t(p.nRs3),
        std::size_t(p.nabasis()),
        var::three_body_type_from_string(p.three_body_type),
        std::size_t(p.nRs3_minus)
    );
}

// Compute rep (n_atoms, rep_size) and optionally grad (n_atoms, rep_size, n_atoms, 3).
void compute(
    const Params &p, const double *R, const int *Z, std::size_t n_atoms, bool with_grad,
    std::vector<double> &rep, std::vector<double> &grad
) {
    const auto Rs2 = linspace_tail(p.nRs2, p.rcut);
    const auto Rs3 = linspace_tail(p.nRs3, p.acut);
    const double w3 = std::sqrt(p.eta3 / M_PI) * p.three_body_weight;
    if (p.default_basis()) {
        std::vector<double> Ts;
        for (int i = 0; i < 2 * p.nFourier; ++i)
            Ts.push_back(M_PI * double(i) / double(2 * p.nFourier - 1));
        if (with_grad) {
            kf::fchl19::generate_fchl_acsf_and_gradients(
                R,
                Z,
                n_atoms,
                p.elements,
                Rs2,
                Rs3,
                Ts,
                p.eta2,
                p.eta3,
                p.zeta,
                p.rcut,
                p.acut,
                p.two_body_decay,
                p.three_body_decay,
                w3,
                rep,
                grad
            );
        } else {
            kf::fchl19::generate_fchl_acsf(
                R,
                Z,
                n_atoms,
                p.elements,
                Rs2,
                Rs3,
                Ts,
                p.eta2,
                p.eta3,
                p.zeta,
                p.rcut,
                p.acut,
                p.two_body_decay,
                p.three_body_decay,
                w3,
                rep
            );
        }
        return;
    }
    const std::vector<double> Rs3m =
        p.nRs3_minus > 0 ? linspace_tail(p.nRs3_minus, p.acut) : std::vector<double>{};
    const auto tb = var::two_body_type_from_string(p.two_body_type);
    const auto ab = var::three_body_type_from_string(p.three_body_type);
    if (with_grad) {
        var::generate_and_gradients(
            R,
            Z,
            n_atoms,
            p.elements,
            Rs2,
            Rs3,
            Rs3m,
            p.eta2,
            p.eta3,
            p.eta3_minus,
            p.zeta,
            p.rcut,
            p.acut,
            p.two_body_decay,
            p.three_body_decay,
            w3,
            tb,
            ab,
            p.nabasis(),
            rep,
            grad
        );
    } else {
        var::generate(
            R,
            Z,
            n_atoms,
            p.elements,
            Rs2,
            Rs3,
            Rs3m,
            p.eta2,
            p.eta3,
            p.eta3_minus,
            p.zeta,
            p.rcut,
            p.acut,
            p.two_body_decay,
            p.three_body_decay,
            w3,
            tb,
            ab,
            p.nabasis(),
            rep
        );
    }
}

py::object run(const DArray &R, const IArray &Z, const Params &p, bool with_grad) {
    p.validate();
    kf::bindings::check_shape(Z, "Z", {-1}, "(n_atoms,)");
    const py::ssize_t n = Z.shape(0);
    kf::bindings::require(n > 0, "Z must not be empty");
    kf::bindings::check_shape(R, "R", {n, 3}, "(n_atoms, 3)");
    const auto rs = static_cast<py::ssize_t>(rep_size(p));
    std::vector<double> rep, grad;
    {
        py::gil_scoped_release nogil;
        compute(p, R.data(), Z.data(), std::size_t(n), with_grad, rep, grad);
    }
    auto X = kf::bindings::from_vector(std::move(rep), {n, rs});
    if (!with_grad) return std::move(X);
    auto dX = kf::bindings::from_vector(std::move(grad), {n, rs, 3 * n});
    return py::make_tuple(X, dX);
}

// Keyword arguments shared by generate / generate_with_gradients.
#define KF_FCHL19_KWARGS                                                                         \
    py::kw_only(), py::arg("elements") = std::vector<int>{1, 6, 7, 8, 16}, py::arg("nRs2") = 24, \
                   py::arg("nRs3") = 20, py::arg("nFourier") = 1, py::arg("eta2") = 0.32,        \
                   py::arg("eta3") = 2.7, py::arg("zeta") = M_PI, py::arg("rcut") = 8.0,         \
                   py::arg("acut") = 8.0, py::arg("two_body_decay") = 1.8,                       \
                   py::arg("three_body_decay") = 0.57, py::arg("three_body_weight") = 13.4,      \
                   py::arg("two_body_type") = "log_normal",                                      \
                   py::arg("three_body_type") = "odd_fourier_rbar", py::arg("nRs3_minus") = 0,   \
                   py::arg("eta3_minus") = 2.7, py::arg("nCosine") = 0

template <bool WithGrad>
py::object entry(
    const DArray &R, const IArray &Z, std::vector<int> elements, int nRs2, int nRs3, int nFourier,
    double eta2, double eta3, double zeta, double rcut, double acut, double two_body_decay,
    double three_body_decay, double three_body_weight, std::string two_body_type,
    std::string three_body_type, int nRs3_minus, double eta3_minus, int nCosine
) {
    const Params p{
        std::move(elements),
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
        three_body_weight,
        std::move(two_body_type),
        std::move(three_body_type),
        nRs3_minus,
        nCosine,
        eta3_minus
    };
    return run(R, Z, p, WithGrad);
}

constexpr const char *kParamsDoc = R"pbdoc(
Parameters
----------
R : ndarray, shape (n_atoms, 3)
    Cartesian coordinates of one molecule (Angstrom).
Z : ndarray, shape (n_atoms,), int32
    Atomic numbers.
elements : list of int, default (1, 6, 7, 8, 16)
    Atomic numbers that define the element channels.
nRs2, nRs3 : int
    Number of radial basis functions for the two- and three-body terms.
nFourier : int
    Number of Fourier harmonics of the angular basis.
eta2, eta3, zeta : float
    Widths of the two-body / three-body radial and angular basis.
rcut, acut : float
    Two-body and three-body cutoff radii (Angstrom).
two_body_decay, three_body_decay, three_body_weight : float
    Distance-decay exponents and three-body weight.
two_body_type : {"log_normal", "gaussian_r", "gaussian_log_r", "gaussian_r_no_pow", "bessel"}
three_body_type : {"odd_fourier_rbar", "cosine_rbar", "odd_fourier_split_r",
                   "cosine_split_r", "cosine_split_r_no_atm"}
    Basis families; the defaults are standard FCHL19.
nRs3_minus, eta3_minus : int, float
    Extra radial basis for the split-r three-body variants.
nCosine : int
    Number of cosine terms for the cosine-series three-body variants.
)pbdoc";

}  // namespace

PYBIND11_MODULE(fchl19_repr, m) {
    m.doc() = "FCHL19 (FCHL-ACSF) atom-centred descriptors and their Jacobians.";

    m.def(
        "rep_size",
        [](std::size_t n_elements,
           int nRs2,
           int nRs3,
           int nFourier,
           std::string three_body_type,
           int nRs3_minus,
           int nCosine) {
            Params p{
                std::vector<int>(n_elements, 0),
                nRs2,
                nRs3,
                nFourier,
                0.32,
                2.7,
                M_PI,
                8.0,
                8.0,
                1.8,
                0.57,
                13.4,
                "log_normal",
                std::move(three_body_type),
                nRs3_minus,
                nCosine,
                2.7
            };
            return rep_size(p);
        },
        py::arg("n_elements"),
        py::kw_only(),
        py::arg("nRs2") = 24,
        py::arg("nRs3") = 20,
        py::arg("nFourier") = 1,
        py::arg("three_body_type") = "odd_fourier_rbar",
        py::arg("nRs3_minus") = 0,
        py::arg("nCosine") = 0,
        "Descriptor length per atom for the given basis sizes."
    );

    static const std::string generate_doc =
        std::string("FCHL19 descriptors of one molecule.\n") + kParamsDoc +
        "\nReturns\n-------\nX : ndarray, shape (n_atoms, rep_size)\n";
    static const std::string gradients_doc =
        std::string("FCHL19 descriptors and their Jacobian with respect to R.\n") + kParamsDoc +
        "\nReturns\n-------\nX : ndarray, shape (n_atoms, rep_size)\n"
        "dX : ndarray, shape (n_atoms, rep_size, 3 n_atoms)\n"
        "    ``dX[i, k, 3a + c] = d X[i, k] / d R[a, c]``.\n";

    m.def(
        "generate",
        &entry<false>,
        py::arg("R"),
        py::arg("Z"),
        KF_FCHL19_KWARGS,
        generate_doc.c_str()
    );

    m.def(
        "generate_with_gradients",
        &entry<true>,
        py::arg("R"),
        py::arg("Z"),
        KF_FCHL19_KWARGS,
        gradients_doc.c_str()
    );
}
