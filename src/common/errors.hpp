#pragma once
// Exception types shared by core code and bindings (see docs/conventions.md).
//   std::invalid_argument  -> Python ValueError       (bad shapes / values)
//   kf::LinAlgError        -> kernelforge.LinAlgError (numerical failure, e.g. not SPD)
//   std::runtime_error     -> Python RuntimeError     (internal errors)

#include <stdexcept>
#include <string>

namespace kf {

class LinAlgError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Map a LAPACK `info` code to an exception: info < 0 is an internal error (we passed
// an illegal argument), info > 0 is a numerical failure reported as LinAlgError.
template <class Int>
inline void check_lapack(Int info, const char *routine, const char *what_failed) {
    if (info == 0) return;
    if (info < 0) {
        throw std::runtime_error(
            std::string("internal error: illegal argument ") + std::to_string(-info) + " to " +
            routine
        );
    }
    throw LinAlgError(
        std::string(what_failed) + " (" + routine + " info=" + std::to_string(info) + ")"
    );
}

}  // namespace kf
