#pragma once
// Shared helpers for the CPU pybind11 modules.
//
// Conventions (see docs/conventions.md):
//  * inputs are C-contiguous float64 / int32 arrays (`DArray`, `IArray`);
//  * invalid arguments raise ValueError (std::invalid_argument);
//  * numerical failures raise kernelforge.LinAlgError (kf::LinAlgError);
//  * outputs are NumPy arrays that own their (64-byte aligned) memory;
//  * compute runs with the GIL released (`py::gil_scoped_release`).

#include "common/aligned_alloc64.hpp"
#include "common/errors.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace kf::bindings {

namespace py = pybind11;

template <class T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;
using DArray = CArray<double>;
using IArray = CArray<std::int32_t>;

[[noreturn]] inline void value_error(const std::string &msg) {
    throw std::invalid_argument(msg);
}

inline void require(bool ok, const std::string &msg) {
    if (!ok) value_error(msg);
}

// Check ndim and (optionally) exact extents; -1 means "any".
inline void check_shape(
    const py::array &a, const char *name, std::initializer_list<py::ssize_t> shape, const char *doc
) {
    const auto nd = static_cast<py::ssize_t>(shape.size());
    if (a.ndim() != nd) {
        value_error(
            std::string(name) + " must be " + std::to_string(nd) + "D " + doc + ", got " +
            std::to_string(a.ndim()) + "D"
        );
    }
    py::ssize_t ax = 0;
    for (const py::ssize_t want : shape) {
        if (want >= 0 && a.shape(ax) != want) {
            value_error(
                std::string(name) + " has wrong shape: axis " + std::to_string(ax) + " is " +
                std::to_string(a.shape(ax)) + ", expected " + std::to_string(want) + " " + doc
            );
        }
        ++ax;
    }
}

inline void check_positive(double v, const char *name) {
    if (!(v > 0.0)) value_error(std::string(name) + " must be > 0");
}

// Uninitialised C-contiguous float64 array with 64-byte aligned, NumPy-owned storage.
inline py::array_t<double> aligned_array(const std::vector<py::ssize_t> &shape) {
    std::size_t n = 1;
    for (const auto s : shape)
        n *= static_cast<std::size_t>(s);
    double *p = aligned_alloc_64(n);
    py::capsule owner(p, [](void *q) { aligned_free_64(q); });
    std::vector<py::ssize_t> strides(shape.size());
    py::ssize_t stride = sizeof(double);
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return py::array_t<double>(shape, strides, p, owner);
}

// Move a std::vector into a NumPy array (no copy).
template <class T>
py::array_t<T> from_vector(std::vector<T> &&v, const std::vector<py::ssize_t> &shape) {
    auto *heap = new std::vector<T>(std::move(v));
    py::capsule owner(heap, [](void *q) { delete static_cast<std::vector<T> *>(q); });
    std::vector<py::ssize_t> strides(shape.size());
    py::ssize_t stride = sizeof(T);
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    return py::array_t<T>(shape, strides, heap->data(), owner);
}

// Translate kf::LinAlgError into the single Python class kernelforge.LinAlgError
// (defined in kernelforge/_errors.py so every extension module raises the same type).
inline void register_linalg_error() {
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const kf::LinAlgError &e) {
            const py::object cls = py::module_::import("kernelforge._errors").attr("LinAlgError");
            PyErr_SetString(cls.ptr(), e.what());
        }
    });
}

}  // namespace kf::bindings
