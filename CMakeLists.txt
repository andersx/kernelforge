cmake_minimum_required(VERSION 3.18)
project(kernelforge LANGUAGES C CXX)

# CPU modules are C++17. CUDA/Torch modules are C++20 (PyTorch >= 2.14 rejects
# C++17); that is set per target in kf_add_cuda_module, not globally.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake")
set(KF_SRC_DIR "${CMAKE_SOURCE_DIR}/src")

# ---- Options -----------------------------------------------------------------
option(KF_BLAS_ILP64 "Use 64-bit integers for BLAS/LAPACK (ILP64)" OFF)
# CUDA/Torch extensions are opt-in so CPU wheels and plain `make install` never
# pull in nvcc/torch.
option(KF_WITH_CUDA "Build CUDA + Torch extensions" OFF)
# Companion-package mode (packaging/kernelforge-cuda): build/install only the
# CUDA extension modules, no CPU kernels and no Python package files.
option(KF_CUDA_ONLY "Build only CUDA companion extensions" OFF)

if(KF_CUDA_ONLY AND NOT KF_WITH_CUDA)
  message(FATAL_ERROR "KF_CUDA_ONLY=ON requires KF_WITH_CUDA=ON")
endif()

if(KF_WITH_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR
      "KF_WITH_CUDA=ON but no CUDA compiler was found. "
      "Install a CUDA toolkit / set CMAKE_CUDA_COMPILER, or build with -DKF_WITH_CUDA=OFF.")
  endif()
  enable_language(CUDA)
endif()

# ---- Platform toolchain ------------------------------------------------------
if(APPLE)
  add_compile_definitions(ACCELERATE_NEW_LAPACK)
  # conda-build honours the feedstock arch + deployment target; only local and
  # cibuildwheel builds need the Homebrew LLVM / libomp setup below.
  if(NOT DEFINED ENV{CONDA_BUILD})
    # Homebrew libomp on macos-26 runners targets macOS 26; keep the deployment
    # target at least that high so delocate accepts the vendored dylib.
    if(DEFINED ENV{MACOSX_DEPLOYMENT_TARGET} AND NOT "$ENV{MACOSX_DEPLOYMENT_TARGET}" STREQUAL "")
      set(CMAKE_OSX_DEPLOYMENT_TARGET "$ENV{MACOSX_DEPLOYMENT_TARGET}" CACHE STRING "" FORCE)
    elseif(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
      set(CMAKE_OSX_DEPLOYMENT_TARGET "26.0" CACHE STRING "" FORCE)
    endif()
    set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "" FORCE)
    # Homebrew clang + Accelerate + OpenMP need libc++ from the LLVM keg.
    add_compile_options(-stdlib=libc++)
    add_link_options(
      -stdlib=libc++
      -L/opt/homebrew/opt/llvm/lib/c++
      -Wl,-rpath,/opt/homebrew/opt/llvm/lib/c++)
  endif()
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE pybind11_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

find_package(OpenMP REQUIRED)
if(APPLE AND NOT DEFINED ENV{CONDA_BUILD})
  # Apple/Homebrew Clang requires explicit flags.
  add_compile_options(-Xclang -fopenmp -I/opt/homebrew/opt/libomp/include)
  add_link_options(-L/opt/homebrew/opt/libomp/lib -lomp)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:${OpenMP_CXX_FLAGS}>)
  add_link_options(${OpenMP_CXX_FLAGS})
endif()

include(KfBlas)
include(KfModules)

# ---- CPU modules -------------------------------------------------------------
# Core sources (src/core) are pure C++; pybind11 code lives in src/bindings/cpu.
if(NOT KF_CUDA_ONLY)
  kf_add_cpp_module(global_kernels
    SOURCES  src/core/kernels/global_kernels.cpp
    BINDINGS src/bindings/cpu/global_kernels.cpp)

  kf_add_cpp_module(local_kernels
    SOURCES  src/core/kernels/local_kernels.cpp
    BINDINGS src/bindings/cpu/local_kernels.cpp)

  kf_add_cpp_module(fchl18_kernel
    SOURCES  src/core/kernels/fchl18_scalar.cpp
             src/core/kernels/fchl18_gradient.cpp
             src/core/kernels/fchl18_hessian.cpp
             src/core/representations/fchl18_repr.cpp
    BINDINGS src/bindings/cpu/fchl18_kernel.cpp
             src/bindings/cpu/fchl18_scalar.cpp
             src/bindings/cpu/fchl18_jacobian.cpp
             src/bindings/cpu/fchl18_hessian.cpp
             src/bindings/cpu/fchl18_full.cpp)

  kf_add_cpp_module(fchl18_repr
    SOURCES  src/core/representations/fchl18_repr.cpp
    BINDINGS src/bindings/cpu/fchl18_repr.cpp)

  kf_add_cpp_module(fchl19_repr
    SOURCES  src/core/representations/fchl19_repr.cpp
             src/core/representations/fchl19_variants.cpp
    BINDINGS src/bindings/cpu/fchl19_repr.cpp)
  # FCHL19 descriptors and analytic gradients require IEEE-754 arithmetic
  # (no -ffast-math reassociation, reciprocal approximations, or clamp/NaN elision).
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    target_compile_options(kf_fchl19_repr PRIVATE -fno-fast-math)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "Intel")
    target_compile_options(kf_fchl19_repr PRIVATE -fp-model=precise)
  endif()

  kf_add_cpp_module(invdist_repr
    SOURCES  src/core/representations/invdist_repr.cpp
    BINDINGS src/bindings/cpu/invdist_repr.cpp)

  kf_add_cpp_module(rff
    SOURCES  src/core/rff/rff_features.cpp src/core/rff/rff_elemental.cpp
    BINDINGS src/bindings/cpu/rff_features.cpp src/bindings/cpu/rff_elemental.cpp)

  kf_add_cpp_module(linalg
    SOURCES  src/core/linalg/linalg.cpp
    BINDINGS src/bindings/cpu/linalg.cpp)
  # LAPACK wrappers gain nothing from -ffast-math, and condition_number returns inf and
  # checks rcond for NaN, which fast-math lets clang drop (macOS returned cond 3e-5 for a
  # singular matrix). The later flag wins.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    target_compile_options(kf_linalg PRIVATE -fno-fast-math)
  endif()
endif()

# ---- CUDA + Torch modules ----------------------------------------------------
if(KF_WITH_CUDA)
  include(KfTorch)

  # cuRFP: Rectangular Full Packed Cholesky on cuBLAS/cuSOLVER (plain C API)
  # plus Ozaki-II emulated FP64 routines (cuBLASLt, compiled on CUDA >= 13.1).
  set(_kf_curfp_sources
    src/cuda/curfp/curfp_handle.cpp
    src/cuda/curfp/curfp_pftrf.cpp
    src/cuda/curfp/curfp_pftrs.cpp
    src/cuda/curfp/curfp_potrf_info.cu
    src/cuda/curfp/curfp_ssfr2.cpp
    src/cuda/curfp/curfp_ssfrk.cpp)
  if(KF_CURFP_HAS_OZAKI)
    list(APPEND _kf_curfp_sources
      src/cuda/curfp/curfp_oz_engine.cu
      src/cuda/curfp/curfp_dpftrf_oz.cu
      src/cuda/curfp/curfp_dpftrs_oz.cpp
      src/cuda/curfp/curfp_dense_oz.cpp)
  endif()
  add_library(kf_curfp STATIC ${_kf_curfp_sources})
  target_include_directories(kf_curfp PUBLIC ${KF_SRC_DIR})
  target_link_libraries(kf_curfp PUBLIC
    CUDA::cublas CUDA::cublasLt CUDA::cusolver CUDA::cudart)
  target_compile_definitions(kf_curfp PUBLIC
    KF_CURFP_HAS_OZAKI=$<BOOL:${KF_CURFP_HAS_OZAKI}>)
  # Do NOT enable --use_fast_math on kf_curfp: curfp_potrf_info relies on IEEE
  # NaN checks and curfp_oz_engine operates on exact FP64 values.
  target_compile_options(kf_curfp PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  set(_kf_curfp_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(NOT _kf_curfp_cuda_archs)
    if(DEFINED ENV{TORCH_CUDA_ARCH_LIST} AND NOT "$ENV{TORCH_CUDA_ARCH_LIST}" STREQUAL "")
      string(REPLACE " " ";" _kf_torch_archs "$ENV{TORCH_CUDA_ARCH_LIST}")
      set(_kf_curfp_cuda_archs "")
      foreach(_arch IN LISTS _kf_torch_archs)
        string(REGEX REPLACE "\\+PTX$" "" _arch_clean "${_arch}")
        string(REPLACE "." "" _arch_num "${_arch_clean}")
        if(_arch_num MATCHES "^[0-9]+$")
          list(APPEND _kf_curfp_cuda_archs "${_arch_num}")
        endif()
      endforeach()
    endif()
    if(NOT _kf_curfp_cuda_archs)
      set(_kf_curfp_cuda_archs 75)
    endif()
  endif()
  set_target_properties(kf_curfp PROPERTIES
    CXX_STANDARD 17
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES "${_kf_curfp_cuda_archs}")

  kf_add_cuda_module(cuda_global_kernels
    SOURCES src/cuda/kernels/global_kernels.cu src/bindings/cuda/global_kernels.cpp
    LIBS    kf_curfp)

  kf_add_cuda_module(cuda_local_kernels
    SOURCES src/cuda/kernels/local_kernels.cu
            src/cuda/kernels/local_packed_kernels.cu
            src/bindings/cuda/local_kernels.cpp
    LIBS    CUDA::cublas)

  kf_add_cuda_module(cuda_fchl18_kernel
    SOURCES src/cuda/kernels/fchl18_kernel.cu
            src/cuda/kernels/fchl18_jacobian.cu
            src/cuda/kernels/fchl18_hessian.cu
            src/cuda/kernels/fchl18_full.cu
            src/bindings/cuda/fchl18_kernel.cpp)

  kf_add_cuda_module(cuda_fchl18_repr
    SOURCES src/cuda/representations/fchl18_repr.cu src/bindings/cuda/fchl18_repr.cpp)

  # Omit --use_fast_math so FP64 and FP32 FCHL19 descriptors and analytic
  # gradients retain full IEEE-754 accuracy (especially near-collinear angles).
  kf_add_cuda_module(cuda_fchl19_repr
    NO_FAST_MATH
    SOURCES src/cuda/representations/fchl19_repr.cu src/bindings/cuda/fchl19_repr.cpp)

  kf_add_cuda_module(cuda_invdist_repr
    SOURCES src/cuda/representations/invdist_repr.cu src/bindings/cuda/invdist_repr.cpp)

  kf_add_cuda_module(cuda_rff
    SOURCES src/cuda/rff/rff_features.cu src/bindings/cuda/rff_features.cpp
    LIBS    kf_curfp)

  kf_add_cuda_module(cuda_linalg
    SOURCES src/cuda/linalg/solvers.cu src/bindings/cuda/solvers.cpp
    LIBS    CUDA::cublas CUDA::cusolver)
else()
  message(STATUS "KF_WITH_CUDA=OFF — skipping CUDA kernel extensions")
endif()

# ---- Install -----------------------------------------------------------------
get_property(_kf_modules GLOBAL PROPERTY KF_MODULES)
if(NOT _kf_modules)
  message(FATAL_ERROR "No extension modules were configured to build")
endif()

# Compiled modules are private: kernelforge/_ext/<module>. The public API lives in
# the Python subpackages (kernelforge.kernels, .representations, .rff, .linalg, .cuda).
install(TARGETS ${_kf_modules}
  LIBRARY DESTINATION kernelforge/_ext   # Linux/macOS
  RUNTIME DESTINATION kernelforge/_ext)  # Windows (.pyd)

if(KF_WITH_CUDA)
  file(GLOB _kf_cuda_stubs CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/python/kernelforge/_ext/cuda_*.pyi")
  if(_kf_cuda_stubs)
    install(FILES ${_kf_cuda_stubs} DESTINATION kernelforge/_ext)
  endif()
endif()

# The full package installs Python sources via wheel.packages; companion mode
# only drops CUDA extension modules into an existing kernelforge/ install.
if(NOT KF_CUDA_ONLY)
  install(FILES python/kernelforge/__init__.py DESTINATION kernelforge)
endif()
