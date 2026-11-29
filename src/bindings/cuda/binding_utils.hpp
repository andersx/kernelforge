#pragma once
// Shared helpers for the CUDA/Torch pybind11 modules.
//
//   m.def("name", kf::cuda::bindings::entry(&impl), py::arg(...), ...,
//         py::call_guard<py::gil_scoped_release>());
//
// entry() wraps a C++ callable so that before it runs
//   * every CUDA tensor argument is checked to live on the same device, and
//   * a CUDAGuard makes that device current (multi-GPU correctness: streams,
//     handles and allocations then all target the inputs' device).

#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace kf::cuda::bindings {

namespace detail {

inline void collect_device(std::optional<c10::Device> &dev, const at::Tensor &t) {
    if (!t.defined() || !t.is_cuda()) return;
    if (!dev) {
        dev = t.device();
        return;
    }
    TORCH_CHECK_VALUE(
        *dev == t.device(),
        "all input tensors must be on the same CUDA device (got ",
        *dev,
        " and ",
        t.device(),
        ")"
    );
}

inline void collect_device(std::optional<c10::Device> &dev, const std::optional<at::Tensor> &t) {
    if (t) collect_device(dev, *t);
}

inline void collect_device(std::optional<c10::Device> &dev, const std::vector<at::Tensor> &ts) {
    for (const auto &t : ts)
        collect_device(dev, t);
}

template <class T>
inline void collect_device(std::optional<c10::Device> &, const T &) {}

template <class F>
struct signature : signature<decltype(&F::operator())> {};
template <class R, class... A>
struct signature<R (*)(A...)> {
    using ret = R;
    using args = std::tuple<A...>;
};
template <class C, class R, class... A>
struct signature<R (C::*)(A...) const> : signature<R (*)(A...)> {};
template <class C, class R, class... A>
struct signature<R (C::*)(A...)> : signature<R (*)(A...)> {};

template <class F, class R, class... A>
auto make_entry(F f, std::tuple<A...> *) {
    return [f](A... args) -> R {
        std::optional<c10::Device> dev;
        (collect_device(dev, args), ...);
        c10::cuda::OptionalCUDAGuard guard;
        if (dev) guard.set_device(*dev);
        return f(std::forward<A>(args)...);
    };
}

}  // namespace detail

// Wrap a function pointer or (non-generic) lambda as a device-guarded entry point
// with the same signature, so pybind11 can still deduce argument types.
template <class F>
auto entry(F f) {
    using sig = detail::signature<std::decay_t<F>>;
    return detail::make_entry<F, typename sig::ret>(f, static_cast<typename sig::args *>(nullptr));
}

}  // namespace kf::cuda::bindings
