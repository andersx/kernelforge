// C++ standard library
#include <limits>
#include <stdexcept>
#include <string>

// Third-party libraries
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

// Project headers
#include "common/aligned_alloc64.hpp"
#include "core/kernels/local_kernels.hpp"

namespace py = pybind11;

static inline void check_shape(const py::array &arr, std::initializer_list<py::ssize_t> want) {
    if (arr.ndim() != static_cast<py::ssize_t>(want.size()))
        throw std::invalid_argument("Array has wrong rank");
    size_t i = 0;
    for (auto w : want) {
        if (w >= 0 && arr.shape(i) != w)
            throw std::invalid_argument("Array has unexpected shape at dim " + std::to_string(i));
        ++i;
    }
}

static py::array_t<double> py_kernel(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    py::array_t<int, py::array::c_style | py::array::forcecast> n1,
    py::array_t<double, py::array::c_style | py::array::forcecast> x2,
    py::array_t<int, py::array::c_style | py::array::forcecast> q2,
    py::array_t<int, py::array::c_style | py::array::forcecast> n2, double sigma
) {
    if (x1.ndim() != 3 || x2.ndim() != 3 || q1.ndim() != 2 || q2.ndim() != 2 || n1.ndim() != 1 ||
        n2.ndim() != 1) {
        throw std::invalid_argument(
            "Expect shapes: X1(nm1,max_atoms1,rep), X2(nm2,max_atoms2,rep), Q1(nm1,max_atoms1), "
            "Q2(nm2,max_atoms2), N1(nm1), N2(nm2)."
        );
    }

    const int nm1 = static_cast<int>(x1.shape(0));
    const int nm2 = static_cast<int>(x2.shape(0));
    const int max_atoms1 = static_cast<int>(x1.shape(1));
    const int max_atoms2 = static_cast<int>(x2.shape(1));
    const int rep_size = static_cast<int>(x1.shape(2));

    // Cross-check all shapes
    if (x2.shape(2) != rep_size) throw std::invalid_argument("X2 rep_size mismatch.");
    if (q1.shape(1) != max_atoms1 || q1.shape(0) != nm1)
        throw std::invalid_argument("Q1 shape mismatch.");
    if (q2.shape(1) != max_atoms2 || q2.shape(0) != nm2)
        throw std::invalid_argument("Q2 shape mismatch.");
    if (n1.shape(0) != nm1) throw std::invalid_argument("N1 length mismatch.");
    if (n2.shape(0) != nm2) throw std::invalid_argument("N2 length mismatch.");

    const size_t x1N = (size_t)nm1 * max_atoms1 * rep_size;
    const size_t x2N = (size_t)nm2 * max_atoms2 * rep_size;
    const size_t q1N = (size_t)max_atoms1 * nm1;
    const size_t q2N = (size_t)max_atoms2 * nm2;

    // Make aligned (n2 x n1) output
    const std::size_t nelems = nm2 * nm1;
    double *Kptr = aligned_alloc_64(nelems);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(nm1), static_cast<py::ssize_t>(nm2)},
        {static_cast<py::ssize_t>(nm2 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    {
        py::gil_scoped_release nogil;
        kf::local::kernel(
            x1.data(),
            x2.data(),
            q1.data(),
            q2.data(),
            n1.data(),
            n2.data(),
            nm1,
            nm2,
            max_atoms1,
            max_atoms2,
            rep_size,
            sigma,
            Kptr
        );
    }

    return K;
}

static py::array_t<double> py_kernel_symm(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    py::array_t<int, py::array::c_style | py::array::forcecast> n1, double sigma
) {
    if (x1.ndim() != 3 || q1.ndim() != 2 || n1.ndim() != 1) {
        throw std::invalid_argument("Expect shapes: X(nm,max_atoms,rep), Q(nm,max_atoms), N(nm).");
    }

    const int nm1 = static_cast<int>(x1.shape(0));
    const int max_atoms1 = static_cast<int>(x1.shape(1));
    const int rep_size = static_cast<int>(x1.shape(2));

    // Cross-check all shapes
    if (x1.shape(2) != rep_size) throw std::invalid_argument("X rep_size mismatch.");
    if (q1.shape(1) != max_atoms1 || q1.shape(0) != nm1)
        throw std::invalid_argument("Q shape mismatch.");
    if (n1.shape(0) != nm1) throw std::invalid_argument("N length mismatch.");

    const size_t x1N = (size_t)nm1 * max_atoms1 * rep_size;
    const size_t q1N = (size_t)max_atoms1 * nm1;

    // Make aligned (n2 x n1) output
    const std::size_t nelems = nm1 * nm1;
    double *Kptr = aligned_alloc_64(nelems);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(nm1), static_cast<py::ssize_t>(nm1)},
        {static_cast<py::ssize_t>(nm1 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    {
        py::gil_scoped_release nogil;
        kf::local::kernel_symm(
            x1.data(),
            q1.data(),
            n1.data(),
            nm1,
            max_atoms1,
            rep_size,
            sigma,
            Kptr
        );
    }

    return K;
}

// Python wrapper
static py::array_t<double> py_kernel_jacobian_t(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    // (nm2, max_atoms2, rep, 3*max_atoms2)
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    // (nm2, max_atoms2)
    py::array_t<int, py::array::c_style | py::array::forcecast> n1,
    // (nm1, max_atoms1, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> x2,
    // (nm2, max_atoms2, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX2,
    // (nm1, max_atoms1)
    py::array_t<int, py::array::c_style | py::array::forcecast> q2,
    // (nm1,)
    py::array_t<int, py::array::c_style | py::array::forcecast> n2,
    // (nm2,)
    double sigma
) {
    // --- shape checks ---
    if (x1.ndim() != 3 || x2.ndim() != 3 || dX2.ndim() != 4 || q1.ndim() != 2 || q2.ndim() != 2 ||
        n1.ndim() != 1 || n2.ndim() != 1) {
        throw std::invalid_argument(
            "Expected shapes: X1(nm1,max_atoms1,rep), X2(nm2,max_atoms2,rep), "
            "dX2(nm2,max_atoms2,rep,3*max_atoms2), Q1(nm1,max_atoms1), Q2(nm2,max_atoms2), "
            "N1(nm1), N2(nm2)."
        );
    }

    const int nm1 = static_cast<int>(x1.shape(0));
    const int nm2 = static_cast<int>(x2.shape(0));
    const int max_atoms1 = static_cast<int>(x1.shape(1));
    const int max_atoms2 = static_cast<int>(x2.shape(1));
    const int rep_size = static_cast<int>(x1.shape(2));

    if (x2.shape(1) != max_atoms2 || x2.shape(2) != rep_size)
        throw std::invalid_argument("X2 shape mismatch.");
    if (dX2.shape(0) != nm2 || dX2.shape(1) != max_atoms2 || dX2.shape(2) != rep_size ||
        dX2.shape(3) != 3 * max_atoms2)
        throw std::invalid_argument(
            "dX2 shape mismatch (must be (nm2,max_atoms2,rep,3*max_atoms2))."
        );
    if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
        throw std::invalid_argument("Q1 shape mismatch.");
    if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
        throw std::invalid_argument("Q2 shape mismatch.");
    if (n1.shape(0) != nm1) throw std::invalid_argument("N1 length mismatch.");
    if (n2.shape(0) != nm2) throw std::invalid_argument("N2 length mismatch.");

    const std::size_t x1N = static_cast<std::size_t>(nm1) * max_atoms1 * rep_size;
    const std::size_t x2N = static_cast<std::size_t>(nm2) * max_atoms2 * rep_size;
    const std::size_t dXN = static_cast<std::size_t>(nm2) * max_atoms2 * rep_size *
                            (3 * static_cast<std::size_t>(max_atoms2));
    const std::size_t q1N = static_cast<std::size_t>(nm1) * max_atoms1;
    const std::size_t q2N = static_cast<std::size_t>(nm2) * max_atoms2;

    // Compute naq2 = 3 * sum(n2)
    long long naq2_ll = 0;
    for (int b = 0; b < nm2; ++b) {
        int nb = n2.data()[b];
        if (nb < 0) nb = 0;
        if (nb > max_atoms2) nb = max_atoms2;
        naq2_ll += 3ll * nb;
    }
    if (naq2_ll <= 0) {
        // Return an empty (nm1,0) array if there are no derivatives
        std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(nm1), 0};
        std::vector<py::ssize_t> strides{py::ssize_t(0), py::ssize_t(sizeof(double))};
        return py::array_t<double>(shape, strides);
    }
    if (naq2_ll > std::numeric_limits<py::ssize_t>::max())
        throw std::overflow_error("naq2 is too large.");
    const int naq2 = static_cast<int>(naq2_ll);

    // Create aligned output (nm1, naq2), row-major (a*naq2 + q)
    double *Kptr = aligned_alloc_64(static_cast<std::size_t>(nm1) * naq2);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(nm1), static_cast<py::ssize_t>(naq2)},
        {static_cast<py::ssize_t>(naq2 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    // Call C++ implementation (releases GIL for BLAS/OpenMP)
    {
        py::gil_scoped_release release;
        kf::local::kernel_jacobian_t(
            x1.data(),
            x2.data(),
            dX2.data(),
            q1.data(),
            q2.data(),
            n1.data(),
            n2.data(),
            nm1,
            nm2,
            max_atoms1,
            max_atoms2,
            rep_size,
            naq2,
            sigma,
            Kptr
        );
    }

    return K;
}

static py::array_t<double> py_kernel_jacobian(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    // (nm1, max_atoms1, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> dX1,
    // (nm2, max_atoms2, rep)
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    // (nm2, max_atoms2)
    py::array_t<int, py::array::c_style | py::array::forcecast> n1,
    // (nm1, max_atoms1, rep, 3*max_atoms1)
    py::array_t<double, py::array::c_style | py::array::forcecast> x2,
    // (nm1, max_atoms1)
    py::array_t<int, py::array::c_style | py::array::forcecast> q2,
    // (nm1,)
    py::array_t<int, py::array::c_style | py::array::forcecast> n2,
    // (nm2,)
    double sigma
) {
    // --- shape checks ---
    if (x1.ndim() != 3 || x2.ndim() != 3 || dX1.ndim() != 4 || q1.ndim() != 2 || q2.ndim() != 2 ||
        n1.ndim() != 1 || n2.ndim() != 1) {
        throw std::invalid_argument(
            "Expected shapes: X1(nm1,max_atoms1,rep), dX1(nm1,max_atoms1,rep,3*max_atoms1), "
            "X2(nm2,max_atoms2,rep), Q1(nm1,max_atoms1), Q2(nm2,max_atoms2), N1(nm1), N2(nm2)."
        );
    }

    const int nm1 = static_cast<int>(x1.shape(0));
    const int nm2 = static_cast<int>(x2.shape(0));
    const int max_atoms1 = static_cast<int>(x1.shape(1));
    const int max_atoms2 = static_cast<int>(x2.shape(1));
    const int rep_size = static_cast<int>(x1.shape(2));

    if (x2.shape(1) != max_atoms2 || x2.shape(2) != rep_size)
        throw std::invalid_argument("X2 shape mismatch.");
    if (dX1.shape(0) != nm1 || dX1.shape(1) != max_atoms1 || dX1.shape(2) != rep_size ||
        dX1.shape(3) != 3 * max_atoms1)
        throw std::invalid_argument(
            "dX1 shape mismatch (must be (nm1,max_atoms1,rep,3*max_atoms1))."
        );
    if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
        throw std::invalid_argument("Q1 shape mismatch.");
    if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
        throw std::invalid_argument("Q2 shape mismatch.");
    if (n1.shape(0) != nm1) throw std::invalid_argument("N1 length mismatch.");
    if (n2.shape(0) != nm2) throw std::invalid_argument("N2 length mismatch.");

    const std::size_t x1N = static_cast<std::size_t>(nm1) * max_atoms1 * rep_size;
    const std::size_t x2N = static_cast<std::size_t>(nm2) * max_atoms2 * rep_size;
    const std::size_t dXN = static_cast<std::size_t>(nm1) * max_atoms1 * rep_size *
                            (3 * static_cast<std::size_t>(max_atoms1));
    const std::size_t q1N = static_cast<std::size_t>(nm1) * max_atoms1;
    const std::size_t q2N = static_cast<std::size_t>(nm2) * max_atoms2;

    // Compute naq1 = 3 * sum(n1)
    long long naq1_ll = 0;
    for (int a = 0; a < nm1; ++a) {
        int na = n1.data()[a];
        if (na < 0) na = 0;
        if (na > max_atoms1) na = max_atoms1;
        naq1_ll += 3ll * na;
    }
    if (naq1_ll <= 0) {
        // Return an empty (0, nm2) array if there are no derivatives
        std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(0), static_cast<py::ssize_t>(nm2)};
        std::vector<py::ssize_t> strides{
            py::ssize_t(nm2 * sizeof(double)),
            py::ssize_t(sizeof(double))
        };
        return py::array_t<double>(shape, strides);
    }
    if (naq1_ll > std::numeric_limits<py::ssize_t>::max())
        throw std::overflow_error("naq1 is too large.");
    const int naq1 = static_cast<int>(naq1_ll);

    // Create aligned output (naq1, nm2), row-major
    double *Kptr = aligned_alloc_64(static_cast<std::size_t>(naq1) * nm2);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        {static_cast<py::ssize_t>(naq1), static_cast<py::ssize_t>(nm2)},
        {static_cast<py::ssize_t>(nm2 * sizeof(double)), static_cast<py::ssize_t>(sizeof(double))},
        Kptr,
        capsule
    );

    // Call C++ implementation (releases GIL for BLAS/OpenMP)
    {
        py::gil_scoped_release release;
        kf::local::kernel_jacobian(
            x1.data(),
            x2.data(),
            dX1.data(),
            q1.data(),
            q2.data(),
            n1.data(),
            n2.data(),
            nm1,
            nm2,
            max_atoms1,
            max_atoms2,
            rep_size,
            naq1,
            sigma,
            Kptr
        );
    }

    return K;
}

static py::array_t<double> py_kernel_hessian(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    // (nm1, max_atoms1, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> dx1,
    // (nm2, max_atoms2, rep, 3*max_atoms2)
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    // (nm2, max_atoms2)
    py::array_t<int, py::array::c_style | py::array::forcecast> n1,
    // (nm1, max_atoms1, rep, 3*max_atoms1)
    py::array_t<double, py::array::c_style | py::array::forcecast> x2,
    // (nm2, max_atoms2, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> dx2,
    // (nm1, max_atoms1)
    py::array_t<int, py::array::c_style | py::array::forcecast> q2,
    // (nm1,)
    py::array_t<int, py::array::c_style | py::array::forcecast> n2,
    // (nm2,)
    double sigma
) {
    // ---- shape checks ----
    if (x1.ndim() != 3 || x2.ndim() != 3 || dx1.ndim() != 4 || dx2.ndim() != 4 || q1.ndim() != 2 ||
        q2.ndim() != 2 || n1.ndim() != 1 || n2.ndim() != 1) {
        throw std::invalid_argument(
            "Expected: X1(nm1,max_atoms1,rep), dX1(nm1,max_atoms1,rep,3*max_atoms1), "
            "X2(nm2,max_atoms2,rep), dX2(nm2,max_atoms2,rep,3*max_atoms2), "
            "Q1(nm1,max_atoms1), Q2(nm2,max_atoms2), N1(nm1), N2(nm2)."
        );
    }

    const int nm1 = static_cast<int>(x1.shape(0));
    const int max_atoms1 = static_cast<int>(x1.shape(1));
    const int rep = static_cast<int>(x1.shape(2));

    const int nm2 = static_cast<int>(x2.shape(0));
    const int max_atoms2 = static_cast<int>(x2.shape(1));

    if (x2.shape(2) != rep) throw std::invalid_argument("X2 rep mismatch.");
    if (dx1.shape(0) != nm1 || dx1.shape(1) != max_atoms1 || dx1.shape(2) != rep ||
        dx1.shape(3) != 3 * max_atoms1)
        throw std::invalid_argument("dX1 shape mismatch.");
    if (dx2.shape(0) != nm2 || dx2.shape(1) != max_atoms2 || dx2.shape(2) != rep ||
        dx2.shape(3) != 3 * max_atoms2)
        throw std::invalid_argument("dX2 shape mismatch.");
    if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
        throw std::invalid_argument("Q1 shape mismatch.");
    if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
        throw std::invalid_argument("Q2 shape mismatch.");
    if (n1.shape(0) != nm1) throw std::invalid_argument("N1 length mismatch.");
    if (n2.shape(0) != nm2) throw std::invalid_argument("N2 length mismatch.");

    const std::size_t x1N = (std::size_t)nm1 * max_atoms1 * rep;
    const std::size_t x2N = (std::size_t)nm2 * max_atoms2 * rep;
    const std::size_t dx1N = (std::size_t)nm1 * max_atoms1 * rep * (3 * (std::size_t)max_atoms1);
    const std::size_t dx2N = (std::size_t)nm2 * max_atoms2 * rep * (3 * (std::size_t)max_atoms2);
    const std::size_t q1N = (std::size_t)nm1 * max_atoms1;
    const std::size_t q2N = (std::size_t)nm2 * max_atoms2;

    // ---- compute naq1 = 3*sum_a min(max(n1[a],0), max_atoms1), naq2 analogously ----
    long long naq1_ll = 0, naq2_ll = 0;
    for (int a = 0; a < nm1; ++a) {
        int na = n1.data()[a];
        if (na < 0) na = 0;
        if (na > max_atoms1) na = max_atoms1;
        naq1_ll += 3ll * na;
    }
    for (int b = 0; b < nm2; ++b) {
        int nb = n2.data()[b];
        if (nb < 0) nb = 0;
        if (nb > max_atoms2) nb = max_atoms2;
        naq2_ll += 3ll * nb;
    }
    if (naq1_ll < 0 || naq2_ll < 0) throw std::overflow_error("naq1/naq2 negative?");
    if (naq1_ll > std::numeric_limits<py::ssize_t>::max() ||
        naq2_ll > std::numeric_limits<py::ssize_t>::max())
        throw std::overflow_error("naq1/naq2 too large.");
    const int naq1 = static_cast<int>(naq1_ll);
    const int naq2 = static_cast<int>(naq2_ll);

    // If any side has zero derivatives, return an empty shaped array
    if (naq1 == 0 || naq2 == 0) {
        py::array_t<double> K(
            py::array::ShapeContainer{(py::ssize_t)naq1, (py::ssize_t)naq2},
            py::array::StridesContainer{
                (py::ssize_t)(naq2 * sizeof(double)),
                (py::ssize_t)sizeof(double)
            }
        );
        return K;  // NumPy owns a small empty buffer
    }

    // ---- aligned output allocation (naq1 x naq2), row-major ----
    double *Kptr = aligned_alloc_64((std::size_t)naq1 * naq2);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        /*shape*/ py::array::ShapeContainer{(py::ssize_t)naq1, (py::ssize_t)naq2},
        /*strides*/
        py::array::StridesContainer{
            (py::ssize_t)(naq2 * sizeof(double)),
            (py::ssize_t)sizeof(double)
        },
        /*ptr*/ Kptr,
        /*base*/ capsule
    );

    // ---- call C++ (release GIL) ----
    {
        py::gil_scoped_release release;
        kf::local::kernel_hessian(
            x1.data(),
            x2.data(),
            dx1.data(),
            dx2.data(),
            q1.data(),
            q2.data(),
            n1.data(),
            n2.data(),
            nm1,
            nm2,
            max_atoms1,
            max_atoms2,
            rep,
            naq1,
            naq2,
            sigma,
            Kptr
        );
    }

    return K;
}

static py::array_t<double> py_kernel_hessian_symm(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    // (nm1, max_atoms1, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> dx1,
    // (nm1, max_atoms1, rep, 3*max_atoms1)
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    // (nm1, max_atoms1)
    py::array_t<int, py::array::c_style | py::array::forcecast> n1,
    // (nm1,)
    double sigma
) {
    // ---- shape checks ----
    if (x1.ndim() != 3 || dx1.ndim() != 4 || q1.ndim() != 2 || n1.ndim() != 1) {
        throw std::invalid_argument(
            "Expected: X(nm,max_atoms,rep), dX(nm,max_atoms,rep,3*max_atoms), "
            "Q(nm,max_atoms), N(nm)."
        );
    }

    const int nm1 = static_cast<int>(x1.shape(0));
    const int max_atoms1 = static_cast<int>(x1.shape(1));
    const int rep = static_cast<int>(x1.shape(2));

    if (dx1.shape(0) != nm1 || dx1.shape(1) != max_atoms1 || dx1.shape(2) != rep ||
        dx1.shape(3) != 3 * max_atoms1)
        throw std::invalid_argument("dX shape mismatch.");
    if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
        throw std::invalid_argument("Q shape mismatch.");
    if (n1.shape(0) != nm1) throw std::invalid_argument("N length mismatch.");

    const std::size_t x1N = (std::size_t)nm1 * max_atoms1 * rep;
    const std::size_t dx1N = (std::size_t)nm1 * max_atoms1 * rep * (3 * (std::size_t)max_atoms1);
    const std::size_t q1N = (std::size_t)nm1 * max_atoms1;

    // ---- compute naq1 = 3*sum_a min(max(n1[a],0), max_atoms1), naq2 analogously ----
    long long naq1_ll = 0;
    for (int a = 0; a < nm1; ++a) {
        int na = n1.data()[a];
        if (na < 0) na = 0;
        if (na > max_atoms1) na = max_atoms1;
        naq1_ll += 3ll * na;
    }
    if (naq1_ll < 0) throw std::overflow_error("naq1/naq2 negative?");
    if (naq1_ll > std::numeric_limits<py::ssize_t>::max())
        throw std::overflow_error("naq1/naq2 too large.");
    const int naq1 = static_cast<int>(naq1_ll);

    // If any side has zero derivatives, return an empty shaped array
    if (naq1 == 0) {
        py::array_t<double> K(
            py::array::ShapeContainer{(py::ssize_t)naq1, (py::ssize_t)naq1},
            py::array::StridesContainer{
                (py::ssize_t)(naq1 * sizeof(double)),
                (py::ssize_t)sizeof(double)
            }
        );
        return K;  // NumPy owns a small empty buffer
    }

    // ---- aligned output allocation (naq2 x naq1), row-major ----
    double *Kptr = aligned_alloc_64((std::size_t)naq1 * naq1);
    auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });

    py::array_t<double> K(
        /*shape*/ py::array::ShapeContainer{(py::ssize_t)naq1, (py::ssize_t)naq1},
        /*strides*/
        py::array::StridesContainer{
            (py::ssize_t)(naq1 * sizeof(double)),
            (py::ssize_t)sizeof(double)
        },
        /*ptr*/ Kptr,
        /*base*/ capsule
    );

    // ---- call C++ (release GIL) ----
    {
        py::gil_scoped_release release;
        kf::local::kernel_hessian_symm(
            x1.data(),
            dx1.data(),
            q1.data(),
            n1.data(),
            nm1,
            max_atoms1,
            rep,
            naq1,
            sigma,
            Kptr
        );
    }

    return K;
}

// RFP-output (TRANSR='N', UPLO='U'): returns a 1-D array of length nm*(nm+1)/2
static py::array_t<double> py_kernel_symm_rfp(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    py::array_t<int, py::array::c_style | py::array::forcecast> n1, double sigma
) {
    // Expect shapes: X(nm, max_atoms, rep), Q(nm, max_atoms), N(nm)
    if (x1.ndim() != 3 || q1.ndim() != 2 || n1.ndim() != 1) {
        throw std::invalid_argument("Expect X(nm,max_atoms,rep), Q(nm,max_atoms), N(nm).");
    }

    const int nm = static_cast<int>(x1.shape(0));
    const int max_atoms = static_cast<int>(x1.shape(1));
    const int rep_size = static_cast<int>(x1.shape(2));

    // Cross-check shapes
    if (q1.shape(0) != nm || q1.shape(1) != max_atoms)
        throw std::invalid_argument("Q shape mismatch.");
    if (n1.shape(0) != nm) throw std::invalid_argument("N length mismatch.");

    const size_t xN = (size_t)nm * (size_t)max_atoms * (size_t)rep_size;
    const size_t qN = (size_t)nm * (size_t)max_atoms;

    // Allocate aligned RFP output: nt = nm*(nm+1)/2
    const size_t nt = (size_t)nm * (nm + 1ull) / 2ull;
    double *arf_ptr = aligned_alloc_64(nt);
    if (!arf_ptr) throw std::bad_alloc();

    auto capsule = py::capsule(arf_ptr, [](void *p) { aligned_free_64(p); });

    // Call kernel (fills arf_ptr in TRANSR='N', UPLO='U')
    {
        py::gil_scoped_release nogil;
        kf::local::kernel_symm_rfp(
            x1.data(),
            q1.data(),
            n1.data(),
            nm,
            max_atoms,
            rep_size,
            sigma,
            arf_ptr
        );
    }

    // Return as 1-D C-contiguous array without extra copies
    return py::array_t<double>({(py::ssize_t)nt}, {(py::ssize_t)sizeof(double)}, arf_ptr, capsule);
}

// RFP-output symmetric hessian kernel: returns 1-D array of length naq*(naq+1)/2
static py::array_t<double> py_kernel_hessian_symm_rfp(
    py::array_t<double, py::array::c_style | py::array::forcecast> x1,
    // (nm, max_atoms, rep)
    py::array_t<double, py::array::c_style | py::array::forcecast> dx1,
    // (nm, max_atoms, rep, 3*max_atoms)
    py::array_t<int, py::array::c_style | py::array::forcecast> q1,
    // (nm, max_atoms)
    py::array_t<int, py::array::c_style | py::array::forcecast> n1,
    // (nm,)
    double sigma
) {
    // ---- shape checks ----
    if (x1.ndim() != 3 || dx1.ndim() != 4 || q1.ndim() != 2 || n1.ndim() != 1) {
        throw std::invalid_argument(
            "Expected: X(nm,max_atoms,rep), dX(nm,max_atoms,rep,3*max_atoms), "
            "Q(nm,max_atoms), N(nm)."
        );
    }

    const int nm = static_cast<int>(x1.shape(0));
    const int max_atoms = static_cast<int>(x1.shape(1));
    const int rep = static_cast<int>(x1.shape(2));

    if (dx1.shape(0) != nm || dx1.shape(1) != max_atoms || dx1.shape(2) != rep ||
        dx1.shape(3) != 3 * max_atoms)
        throw std::invalid_argument("dX shape mismatch.");
    if (q1.shape(0) != nm || q1.shape(1) != max_atoms)
        throw std::invalid_argument("Q shape mismatch.");
    if (n1.shape(0) != nm) throw std::invalid_argument("N length mismatch.");

    const std::size_t x1N = (std::size_t)nm * max_atoms * rep;
    const std::size_t dx1N = (std::size_t)nm * max_atoms * rep * (3 * (std::size_t)max_atoms);
    const std::size_t q1N = (std::size_t)nm * max_atoms;

    // ---- compute naq = 3*sum_a min(max(n1[a],0), max_atoms) ----
    long long naq_ll = 0;
    for (int a = 0; a < nm; ++a) {
        int na = n1.data()[a];
        if (na < 0) na = 0;
        if (na > max_atoms) na = max_atoms;
        naq_ll += 3ll * na;
    }
    if (naq_ll < 0) throw std::overflow_error("naq negative?");
    if (naq_ll > std::numeric_limits<py::ssize_t>::max())
        throw std::overflow_error("naq too large.");
    const int naq = static_cast<int>(naq_ll);

    // If nothing to compute return empty array
    if (naq == 0) {
        return py::array_t<double>({(py::ssize_t)0}, {(py::ssize_t)sizeof(double)});
    }

    // ---- allocate aligned RFP output: nt = naq*(naq+1)/2 ----
    const size_t nt = (size_t)naq * (naq + 1ull) / 2ull;
    double *arf_ptr = aligned_alloc_64(nt);
    if (!arf_ptr) throw std::bad_alloc();

    auto capsule = py::capsule(arf_ptr, [](void *p) { aligned_free_64(p); });

    // ---- call C++ (release GIL) ----
    {
        py::gil_scoped_release release;
        kf::local::kernel_hessian_symm_rfp(
            x1.data(),
            dx1.data(),
            q1.data(),
            n1.data(),
            nm,
            max_atoms,
            rep,
            naq,
            sigma,
            arf_ptr
        );
    }

    // Return as 1-D C-contiguous array
    return py::array_t<double>({(py::ssize_t)nt}, {(py::ssize_t)sizeof(double)}, arf_ptr, capsule);
}

PYBIND11_MODULE(local_kernels, m) {
    m.doc() = "Local (atom-pair-wise) kernels for FCHL19";

    m.def(
        "kernel_hessian_symm",
        &py_kernel_hessian_symm,
        py::arg("X"),
        py::arg("dX"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric force-force kernel of one set.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X : ndarray, shape (n, max_atoms, rep_size)
Z : ndarray, shape (n, max_atoms), int32
N : ndarray, shape (n,), int32
dX : ndarray, shape (n, max_atoms, rep_size, 3 max_atoms)
sigma : float

Returns
-------
H : ndarray, shape (3 sum(N), 3 sum(N))
)pbdoc"
    );

    m.def(
        "kernel_hessian",
        &py_kernel_hessian,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("dX2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Force-force (second derivative) kernel between two sets.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
dX1 : ndarray, shape (n1, max_atoms1, rep_size, 3 max_atoms1)
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
dX2 : ndarray, shape (n2, max_atoms2, rep_size, 3 max_atoms2)
sigma : float

Returns
-------
H : ndarray, shape (3 sum(N1), 3 sum(N2))
)pbdoc"
    );

    m.def(
        "kernel_jacobian_t",
        &py_kernel_jacobian_t,
        py::arg("X1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("dX2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Kernel derivative with respect to the coordinates of set 2.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
dX2 : ndarray, shape (n2, max_atoms2, rep_size, 3 max_atoms2)
sigma : float

Returns
-------
K : ndarray, shape (n1, 3 sum(N2))
)pbdoc"
    );

    m.def(
        "kernel_jacobian",
        &py_kernel_jacobian,
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Kernel derivative with respect to the coordinates of set 1.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
dX1 : ndarray, shape (n1, max_atoms1, rep_size, 3 max_atoms1)
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
sigma : float

Returns
-------
K : ndarray, shape (3 sum(N1), n2)
)pbdoc"
    );

    m.def(
        "kernel",
        &py_kernel,
        py::arg("X1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Local kernel matrix between two sets.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
sigma : float

Returns
-------
K : ndarray, shape (n1, n2)
)pbdoc"
    );
    m.def(
        "kernel_symm",
        &py_kernel_symm,
        py::arg("X"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric local kernel matrix of one set.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X : ndarray, shape (n, max_atoms, rep_size)
Z : ndarray, shape (n, max_atoms), int32
N : ndarray, shape (n,), int32
sigma : float

Returns
-------
K : ndarray, shape (n, n)
)pbdoc"
    );
    m.def(
        "kernel_symm_rfp",
        &py_kernel_symm_rfp,
        py::arg("X"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric local kernel in RFP packed storage (TRANSR='N', UPLO='U').

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X : ndarray, shape (n, max_atoms, rep_size)
Z : ndarray, shape (n, max_atoms), int32
N : ndarray, shape (n,), int32
sigma : float

Returns
-------
K_rfp : ndarray, shape (n (n + 1) / 2,)
)pbdoc"
    );

    m.def(
        "kernel_hessian_symm_rfp",
        &py_kernel_hessian_symm_rfp,
        py::arg("X"),
        py::arg("dX"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric force-force kernel in RFP packed storage.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X : ndarray, shape (n, max_atoms, rep_size)
Z : ndarray, shape (n, max_atoms), int32
N : ndarray, shape (n,), int32
dX : ndarray, shape (n, max_atoms, rep_size, 3 max_atoms)
sigma : float

Returns
-------
H_rfp : ndarray, shape (D (D + 1) / 2,), D = 3 sum(N)
)pbdoc"
    );

    m.def(
        "kernel_full",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               dx1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               x2,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               dx2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n2,
           double sigma) -> py::array_t<double> {
            if (x1.ndim() != 3 || x2.ndim() != 3 || dx1.ndim() != 4 || dx2.ndim() != 4 ||
                q1.ndim() != 2 || q2.ndim() != 2 || n1.ndim() != 1 || n2.ndim() != 1)
                throw std::invalid_argument("shape error");
            const int nm1 = x1.shape(0), max_atoms1 = x1.shape(1), rep = x1.shape(2);
            const int nm2 = x2.shape(0), max_atoms2 = x2.shape(1);
            if (dx1.shape(0) != nm1 || dx1.shape(1) != max_atoms1 || dx1.shape(2) != rep ||
                dx1.shape(3) != 3 * max_atoms1)
                throw std::invalid_argument("dX1 shape mismatch");
            if (dx2.shape(0) != nm2 || dx2.shape(1) != max_atoms2 || dx2.shape(2) != rep ||
                dx2.shape(3) != 3 * max_atoms2)
                throw std::invalid_argument("dX2 shape mismatch");
            if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
                throw std::invalid_argument("Q1 shape mismatch");
            if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
                throw std::invalid_argument("Q2 shape mismatch");
            if (n1.shape(0) != nm1 || n2.shape(0) != nm2)
                throw std::invalid_argument("N1/N2 length mismatch");

            long long naq1_ll = 0, naq2_ll = 0;
            for (int a = 0; a < nm1; ++a)
                naq1_ll += 3LL * std::max(0, std::min(n1.data()[a], max_atoms1));
            for (int b = 0; b < nm2; ++b)
                naq2_ll += 3LL * std::max(0, std::min(n2.data()[b], max_atoms2));
            const int naq1 = (int)naq1_ll, naq2 = (int)naq2_ll;
            const int rows = nm1 + naq1, cols = nm2 + naq2;

            double *Kptr = aligned_alloc_64((std::size_t)rows * cols);
            auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });
            {
                py::gil_scoped_release release;
                kf::local::kernel_full(
                    x1.data(),
                    x2.data(),
                    dx1.data(),
                    dx2.data(),
                    q1.data(),
                    q2.data(),
                    n1.data(),
                    n2.data(),
                    nm1,
                    nm2,
                    max_atoms1,
                    max_atoms2,
                    rep,
                    naq1,
                    naq2,
                    sigma,
                    Kptr
                );
            }
            return py::array_t<double>(
                {(py::ssize_t)rows, (py::ssize_t)cols},
                {(py::ssize_t)(cols * sizeof(double)), (py::ssize_t)sizeof(double)},
                Kptr,
                capsule
            );
        },
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("dX2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Combined energy + force kernel ``[[K, J_t], [J, H]]``.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
dX1 : ndarray, shape (n1, max_atoms1, rep_size, 3 max_atoms1)
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
dX2 : ndarray, shape (n2, max_atoms2, rep_size, 3 max_atoms2)
sigma : float

Returns
-------
K : ndarray, shape (n1 + 3 sum(N1), n2 + 3 sum(N2))
    Blocks: [:n1, :n2] kernel, [:n1, n2:] jacobian_t, [n1:, :n2] jacobian, [n1:, n2:] hessian.
)pbdoc"
    );

    m.def(
        "kernel_full_symm",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               dx,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n,
           double sigma) -> py::array_t<double> {
            if (x.ndim() != 3 || dx.ndim() != 4 || q.ndim() != 2 || n.ndim() != 1)
                throw std::invalid_argument("shape error");
            const int nm = x.shape(0);
            const int max_atoms = x.shape(1);
            const int rep = x.shape(2);
            if (dx.shape(0) != nm || dx.shape(1) != max_atoms || dx.shape(2) != rep ||
                dx.shape(3) != 3 * max_atoms)
                throw std::invalid_argument("dX shape mismatch");
            if (q.shape(0) != nm || q.shape(1) != max_atoms)
                throw std::invalid_argument("Q shape mismatch");
            if (n.shape(0) != nm) throw std::invalid_argument("N length mismatch");

            long long naq_ll = 0;
            for (int m = 0; m < nm; ++m)
                naq_ll += 3LL * std::max(0, std::min(n.data()[m], max_atoms));
            const int naq = (int)naq_ll;
            const int BIG = nm + naq;

            double *Kptr = aligned_alloc_64((std::size_t)BIG * BIG);
            auto capsule = py::capsule(Kptr, [](void *p) { aligned_free_64(p); });
            {
                py::gil_scoped_release release;
                kf::local::kernel_full_symm(
                    x.data(),
                    dx.data(),
                    q.data(),
                    n.data(),
                    nm,
                    max_atoms,
                    rep,
                    naq,
                    sigma,
                    Kptr
                );
            }
            return py::array_t<double>(
                {(py::ssize_t)BIG, (py::ssize_t)BIG},
                {(py::ssize_t)(BIG * sizeof(double)), (py::ssize_t)sizeof(double)},
                Kptr,
                capsule
            );
        },
        py::arg("X"),
        py::arg("dX"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric combined energy + force kernel of one set.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X : ndarray, shape (n, max_atoms, rep_size)
Z : ndarray, shape (n, max_atoms), int32
N : ndarray, shape (n,), int32
dX : ndarray, shape (n, max_atoms, rep_size, 3 max_atoms)
sigma : float

Returns
-------
K : ndarray, shape (n + 3 sum(N), n + 3 sum(N))
)pbdoc"
    );

    m.def(
        "kernel_full_symm_rfp",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               dx,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n,
           double sigma) -> py::array_t<double> {
            if (x.ndim() != 3 || dx.ndim() != 4 || q.ndim() != 2 || n.ndim() != 1)
                throw std::invalid_argument("shape error");
            const int nm = x.shape(0);
            const int max_atoms = x.shape(1);
            const int rep = x.shape(2);
            if (dx.shape(0) != nm || dx.shape(1) != max_atoms || dx.shape(2) != rep ||
                dx.shape(3) != 3 * max_atoms)
                throw std::invalid_argument("dX shape mismatch");
            if (q.shape(0) != nm || q.shape(1) != max_atoms)
                throw std::invalid_argument("Q shape mismatch");
            if (n.shape(0) != nm) throw std::invalid_argument("N length mismatch");

            long long naq_ll = 0;
            for (int m = 0; m < nm; ++m)
                naq_ll += 3LL * std::max(0, std::min(n.data()[m], max_atoms));
            const int naq = (int)naq_ll;
            const int BIG = nm + naq;
            const std::size_t nt = (std::size_t)BIG * (BIG + 1) / 2;

            double *arf = aligned_alloc_64(nt);
            auto capsule = py::capsule(arf, [](void *p) { aligned_free_64(p); });
            {
                py::gil_scoped_release release;
                kf::local::kernel_full_symm_rfp(
                    x.data(),
                    dx.data(),
                    q.data(),
                    n.data(),
                    nm,
                    max_atoms,
                    rep,
                    naq,
                    sigma,
                    arf
                );
            }
            return py::array_t<double>(
                {(py::ssize_t)nt},
                {(py::ssize_t)sizeof(double)},
                arf,
                capsule
            );
        },
        py::arg("X"),
        py::arg("dX"),
        py::arg("Z"),
        py::arg("N"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Symmetric combined energy + force kernel in RFP packed storage.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X : ndarray, shape (n, max_atoms, rep_size)
Z : ndarray, shape (n, max_atoms), int32
N : ndarray, shape (n,), int32
dX : ndarray, shape (n, max_atoms, rep_size, 3 max_atoms)
sigma : float

Returns
-------
K_rfp : ndarray, shape (D (D + 1) / 2,), D = n + 3 sum(N)
)pbdoc"
    );

    m.def(
        "compute_alpha_desc",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> dx2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n2,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               alpha_F) -> py::array_t<double> {
            if (dx2.ndim() != 4 || n2.ndim() != 1 || alpha_F.ndim() != 1)
                throw std::invalid_argument(
                    "expected dX (n, max_atoms, rep_size, 3 max_atoms), N (n,), alpha_F (3 sum(N),)"
                );
            const int nm2 = static_cast<int>(dx2.shape(0));
            const int max_atoms2 = static_cast<int>(dx2.shape(1));
            const int rep_size = static_cast<int>(dx2.shape(2));
            if (dx2.shape(3) != 3 * max_atoms2) throw std::invalid_argument("dX2 shape mismatch");
            if (n2.shape(0) != nm2) throw std::invalid_argument("N2 length mismatch");
            long long naq2 = 0;
            for (int i = 0; i < nm2; ++i) {
                const int ni = n2.data()[i];
                if (ni < 0 || ni > max_atoms2)
                    throw std::invalid_argument("N2 entries must be in [0, max_atoms]");
                naq2 += 3LL * ni;
            }
            if (alpha_F.shape(0) != naq2)
                throw std::invalid_argument("alpha_F length must equal 3 * sum(N2)");

            // Allocate output: (nm2, max_atoms2, rep_size)
            const std::size_t output_size = (std::size_t)nm2 * max_atoms2 * rep_size;
            double *alpha_desc_ptr = aligned_alloc_64(output_size);
            auto capsule = py::capsule(alpha_desc_ptr, [](void *p) { aligned_free_64(p); });

            {
                py::gil_scoped_release release;
                kf::local::compute_alpha_desc(
                    dx2.data(),
                    n2.data(),
                    nm2,
                    max_atoms2,
                    rep_size,
                    alpha_F.data(),
                    alpha_desc_ptr
                );
            }

            return py::array_t<double>(
                {(py::ssize_t)nm2, (py::ssize_t)max_atoms2, (py::ssize_t)rep_size},
                {(py::ssize_t)(max_atoms2 * rep_size * sizeof(double)),
                 (py::ssize_t)(rep_size * sizeof(double)),
                 (py::ssize_t)sizeof(double)},
                alpha_desc_ptr,
                capsule
            );
        },
        py::arg("dX"),
        py::arg("N"),
        py::arg("alpha_F"),
        R"pbdoc(
Project the derivative-row coefficients into descriptor space for the ``*_matvec``
predictors.

Parameters
----------
dX : ndarray, shape (n, max_atoms, rep_size, 3 max_atoms)
N : ndarray, shape (n,), int32
alpha_F : ndarray, shape (3 sum(N),)
    Coefficients of the derivative rows (as in kernel_full).

Returns
-------
alpha_desc : ndarray, shape (n, max_atoms, rep_size)
)pbdoc"
    );

    m.def(
        "kernel_hessian_matvec",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               dx1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               x2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n2,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               alpha_desc,
           double sigma) -> py::array_t<double> {
            if (x1.ndim() != 3 || dx1.ndim() != 4 || x2.ndim() != 3 || alpha_desc.ndim() != 3 ||
                q1.ndim() != 2 || q2.ndim() != 2 || n1.ndim() != 1 || n2.ndim() != 1)
                throw std::invalid_argument("shape error");

            const int nm1 = static_cast<int>(x1.shape(0));
            const int max_atoms1 = static_cast<int>(x1.shape(1));
            const int rep_size = static_cast<int>(x1.shape(2));
            const int nm2 = static_cast<int>(x2.shape(0));
            const int max_atoms2 = static_cast<int>(x2.shape(1));

            if (dx1.shape(0) != nm1 || dx1.shape(1) != max_atoms1 || dx1.shape(2) != rep_size ||
                dx1.shape(3) != 3 * max_atoms1)
                throw std::invalid_argument("dX1 shape mismatch");
            if (x2.shape(1) != max_atoms2 || x2.shape(2) != rep_size)
                throw std::invalid_argument("X2 shape mismatch");
            if (alpha_desc.shape(0) != nm2 || alpha_desc.shape(1) != max_atoms2 ||
                alpha_desc.shape(2) != rep_size)
                throw std::invalid_argument("alpha_desc shape mismatch");
            if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
                throw std::invalid_argument("Q1 shape mismatch");
            if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
                throw std::invalid_argument("Q2 shape mismatch");
            if (n1.shape(0) != nm1 || n2.shape(0) != nm2)
                throw std::invalid_argument("N1/N2 length mismatch");

            // Compute naq1 = 3*sum(n1)
            long long naq1_ll = 0;
            for (int a = 0; a < nm1; ++a)
                naq1_ll += 3LL * std::max(0, std::min(n1.data()[a], max_atoms1));
            const int naq1 = static_cast<int>(naq1_ll);

            // Allocate output: (naq1,)
            double *F_ptr = aligned_alloc_64((std::size_t)naq1);
            auto capsule = py::capsule(F_ptr, [](void *p) { aligned_free_64(p); });

            {
                py::gil_scoped_release release;
                kf::local::kernel_hessian_matvec(
                    x1.data(),
                    dx1.data(),
                    x2.data(),
                    alpha_desc.data(),
                    q1.data(),
                    q2.data(),
                    n1.data(),
                    n2.data(),
                    nm1,
                    nm2,
                    max_atoms1,
                    max_atoms2,
                    rep_size,
                    naq1,
                    sigma,
                    F_ptr
                );
            }

            return py::array_t<double>(
                {(py::ssize_t)naq1},
                {(py::ssize_t)sizeof(double)},
                F_ptr,
                capsule
            );
        },
        py::arg("X1"),
        py::arg("dX1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
``H(set1, set2) @ alpha_F`` without forming the Hessian kernel.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
dX1 : ndarray, shape (n1, max_atoms1, rep_size, 3 max_atoms1)
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
alpha_desc : ndarray, shape (n2, max_atoms2, rep_size)
    From ``compute_alpha_desc(dX2, Z2, N2, alpha_F)``.
sigma : float

Returns
-------
dY : ndarray, shape (3 sum(N1),)
    The derivative rows of ``kernel_full`` applied to the coefficients (+d/dR1, flat,
    kernel_full row order). See *Signs* in docs/conventions.md for the forces.
)pbdoc"
    );

    m.def(
        "kernel_matvec",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               x2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n2,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               alpha_E,
           double sigma) -> py::array_t<double> {
            if (x1.ndim() != 3 || x2.ndim() != 3 || alpha_E.ndim() != 1 || q1.ndim() != 2 ||
                q2.ndim() != 2 || n1.ndim() != 1 || n2.ndim() != 1)
                throw std::invalid_argument("shape error");

            const int nm1 = static_cast<int>(x1.shape(0));
            const int max_atoms1 = static_cast<int>(x1.shape(1));
            const int rep_size = static_cast<int>(x1.shape(2));
            const int nm2 = static_cast<int>(x2.shape(0));
            const int max_atoms2 = static_cast<int>(x2.shape(1));

            if (x2.shape(2) != rep_size) throw std::invalid_argument("X2 rep_size mismatch");
            if (alpha_E.shape(0) != nm2) throw std::invalid_argument("alpha_E length mismatch");
            if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
                throw std::invalid_argument("Q1 shape mismatch");
            if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
                throw std::invalid_argument("Q2 shape mismatch");
            if (n1.shape(0) != nm1 || n2.shape(0) != nm2)
                throw std::invalid_argument("N1/N2 length mismatch");

            auto E = py::array_t<double>(nm1);
            {
                auto Ev = E.mutable_unchecked<1>();
                {
                    py::gil_scoped_release nogil;
                    kf::local::kernel_matvec(
                        x1.data(),
                        x2.data(),
                        alpha_E.data(),
                        q1.data(),
                        q2.data(),
                        n1.data(),
                        n2.data(),
                        nm1,
                        nm2,
                        max_atoms1,
                        max_atoms2,
                        rep_size,
                        sigma,
                        Ev.mutable_data(0)
                    );
                }
            }
            return E;
        },
        py::arg("X1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Energies ``K(set1, set2) @ alpha`` without forming the kernel.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
alpha : ndarray, shape (n2,)
sigma : float

Returns
-------
E : ndarray, shape (n1,)
)pbdoc"
    );

    m.def(
        "kernel_jacobian_t_matvec",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               x2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n2,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               alpha_desc,
           double sigma) -> py::array_t<double> {
            if (x1.ndim() != 3 || x2.ndim() != 3 || alpha_desc.ndim() != 3 || q1.ndim() != 2 ||
                q2.ndim() != 2 || n1.ndim() != 1 || n2.ndim() != 1)
                throw std::invalid_argument("shape error");

            const int nm1 = static_cast<int>(x1.shape(0));
            const int max_atoms1 = static_cast<int>(x1.shape(1));
            const int rep_size = static_cast<int>(x1.shape(2));
            const int nm2 = static_cast<int>(x2.shape(0));
            const int max_atoms2 = static_cast<int>(x2.shape(1));

            if (x2.shape(2) != rep_size) throw std::invalid_argument("X2 rep_size mismatch");
            if (alpha_desc.shape(0) != nm2 || alpha_desc.shape(1) != max_atoms2 ||
                alpha_desc.shape(2) != rep_size)
                throw std::invalid_argument("alpha_desc shape mismatch");
            if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
                throw std::invalid_argument("Q1 shape mismatch");
            if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
                throw std::invalid_argument("Q2 shape mismatch");
            if (n1.shape(0) != nm1 || n2.shape(0) != nm2)
                throw std::invalid_argument("N1/N2 length mismatch");

            // Allocate output: (nm1,)
            py::array_t<double> E({(py::ssize_t)nm1});
            auto Ev = E.mutable_unchecked<1>();

            {
                py::gil_scoped_release release;
                kf::local::kernel_jacobian_t_matvec(
                    x1.data(),
                    x2.data(),
                    alpha_desc.data(),
                    q1.data(),
                    q2.data(),
                    n1.data(),
                    n2.data(),
                    nm1,
                    nm2,
                    max_atoms1,
                    max_atoms2,
                    rep_size,
                    sigma,
                    Ev.mutable_data(0)
                );
            }
            return E;
        },
        py::arg("X1"),
        py::arg("Z1"),
        py::arg("N1"),
        py::arg("X2"),
        py::arg("Z2"),
        py::arg("N2"),
        py::arg("alpha_desc"),
        py::kw_only(),
        py::arg("sigma"),
        R"pbdoc(
Energies ``J_t(set1, set2) @ alpha_F`` without forming the Jacobian kernel.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
alpha_desc : ndarray, shape (n2, max_atoms2, rep_size)
sigma : float

Returns
-------
E : ndarray, shape (n1,)
)pbdoc"
    );

    m.def(
        "kernel_full_matvec",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> x1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               dx1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q1,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n1,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               x2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               q2,
           py::array_t<int, py::array::c_style | py::array::forcecast>
               n2,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               alpha_E,
           py::array_t<double, py::array::c_style | py::array::forcecast>
               alpha_desc,
           double sigma) -> py::tuple {
            if (x1.ndim() != 3 || dx1.ndim() != 4 || x2.ndim() != 3 || alpha_desc.ndim() != 3 ||
                alpha_E.ndim() != 1 || q1.ndim() != 2 || q2.ndim() != 2 || n1.ndim() != 1 ||
                n2.ndim() != 1)
                throw std::invalid_argument("shape error");

            const int nm1 = static_cast<int>(x1.shape(0));
            const int max_atoms1 = static_cast<int>(x1.shape(1));
            const int rep_size = static_cast<int>(x1.shape(2));
            const int nm2 = static_cast<int>(x2.shape(0));
            const int max_atoms2 = static_cast<int>(x2.shape(1));

            if (dx1.shape(0) != nm1 || dx1.shape(1) != max_atoms1 || dx1.shape(2) != rep_size ||
                dx1.shape(3) != 3 * max_atoms1)
                throw std::invalid_argument("dX1 shape mismatch");
            if (x2.shape(2) != rep_size) throw std::invalid_argument("X2 rep_size mismatch");
            if (alpha_desc.shape(0) != nm2 || alpha_desc.shape(1) != max_atoms2 ||
                alpha_desc.shape(2) != rep_size)
                throw std::invalid_argument("alpha_desc shape mismatch");
            if (alpha_E.shape(0) != nm2) throw std::invalid_argument("alpha_E length mismatch");
            if (q1.shape(0) != nm1 || q1.shape(1) != max_atoms1)
                throw std::invalid_argument("Q1 shape mismatch");
            if (q2.shape(0) != nm2 || q2.shape(1) != max_atoms2)
                throw std::invalid_argument("Q2 shape mismatch");
            if (n1.shape(0) != nm1 || n2.shape(0) != nm2)
                throw std::invalid_argument("N1/N2 length mismatch");

            // Compute naq1 = 3*sum(n1)
            long long naq1_ll = 0;
            for (int a = 0; a < nm1; ++a)
                naq1_ll += 3LL * std::max(0, std::min(n1.data()[a], max_atoms1));
            const int naq1 = static_cast<int>(naq1_ll);

            py::array_t<double> E({(py::ssize_t)nm1});
            py::array_t<double> F({(py::ssize_t)naq1});
            auto Ev = E.mutable_unchecked<1>();
            auto Fv = F.mutable_unchecked<1>();

            {
                py::gil_scoped_release release;
                kf::local::kernel_full_matvec(
                    x1.data(),
                    dx1.data(),
                    x2.data(),
                    alpha_desc.data(),
                    alpha_E.data(),
                    q1.data(),
                    q2.data(),
                    n1.data(),
                    n2.data(),
                    nm1,
                    nm2,
                    max_atoms1,
                    max_atoms2,
                    rep_size,
                    naq1,
                    sigma,
                    Ev.mutable_data(0),
                    Fv.mutable_data(0)
                );
            }
            return py::make_tuple(E, F);
        },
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
        R"pbdoc(
Energies and forces from the combined kernel without forming it.

Atoms are compared only with atoms of the same element (``Z``); padding atoms beyond
``N[i]`` are ignored. ``k(x, y) = exp(-||x - y||^2 / (2 sigma^2))`` summed over atom pairs.

Parameters
----------
X1 : ndarray, shape (n1, max_atoms1, rep_size)
Z1 : ndarray, shape (n1, max_atoms1), int32
    Atomic numbers (0 for padding).
N1 : ndarray, shape (n1,), int32
    Atoms per molecule.
dX1 : ndarray, shape (n1, max_atoms1, rep_size, 3 max_atoms1)
X2 : ndarray, shape (n2, max_atoms2, rep_size)
Z2 : ndarray, shape (n2, max_atoms2), int32
    Atomic numbers (0 for padding).
N2 : ndarray, shape (n2,), int32
    Atoms per molecule.
alpha_E : ndarray, shape (n2,)
alpha_desc : ndarray, shape (n2, max_atoms2, rep_size)
sigma : float

Returns
-------
E : ndarray, shape (n1,)
dY : ndarray, shape (3 sum(N1),)
    The derivative rows of ``kernel_full`` applied to the coefficients (+d/dR1, flat,
    kernel_full row order). See *Signs* in docs/conventions.md for the forces.
)pbdoc"
    );
}
