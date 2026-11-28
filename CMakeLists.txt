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
if(NOT KF_CUDA_ONLY)
  kf_add_cpp_module(global_kernels
    SOURCES  src/global_kernels.cpp
    BINDINGS src/global_kernels_bindings.cpp)

  kf_add_cpp_module(local_kernels
    SOURCES  src/local_kernels.cpp
    BINDINGS src/local_kernels_bindings.cpp)

  kf_add_cpp_module(fchl19_repr
    SOURCES  src/fchl19_repr.cpp
    BINDINGS src/fchl19_repr_bindings.cpp)

  kf_add_cpp_module(fchl19v2_repr
    SOURCES  src/fchl19v2_repr.cpp
    BINDINGS src/fchl19v2_repr_bindings.cpp)

  kf_add_cpp_module(invdist_repr
    SOURCES  src/invdist_repr.cpp
    BINDINGS src/invdist_repr_bindings.cpp)

  kf_add_cpp_module(kernelmath
    SOURCES  src/math.cpp
    BINDINGS src/math_bindings.cpp)

  kf_add_cpp_module(kitchen_sinks
    SOURCES  src/rff_features.cpp src/rff_elemental.cpp
    BINDINGS src/rff_features_bindings.cpp src/rff_elemental_bindings.cpp)

  kf_add_cpp_module(fchl18_repr
    SOURCES  src/fchl18_repr.cpp
    BINDINGS src/fchl18_repr_bindings.cpp)

  kf_add_cpp_module(fchl18_kernel
    SOURCES  src/fchl18_kernel.cpp src/fchl18_repr.cpp
             src/fchl18_scalar_kernels.cpp
             src/fchl18_jacobian_kernels.cpp
             src/fchl18_hessian_kernels.cpp
             src/fchl18_full_kernels.cpp
    BINDINGS src/fchl18_kernel_bindings.cpp)
endif()

# ---- CUDA + Torch modules ----------------------------------------------------
if(KF_WITH_CUDA)
  include(KfTorch)

  # cuRFP: Rectangular Full Packed Cholesky on cuBLAS/cuSOLVER (plain C API).
  add_library(kf_curfp STATIC
    src/curfp_handle.cpp
    src/curfp_ssfrk.cpp
    src/curfp_ssfr2.cpp
    src/curfp_spftrf.cpp
    src/curfp_spftrs.cpp
    src/curfp_dpftrf.cpp
    src/curfp_dpftrs.cpp)
  target_include_directories(kf_curfp PUBLIC ${KF_SRC_DIR})
  target_link_libraries(kf_curfp PUBLIC CUDA::cublas CUDA::cusolver)
  target_compile_options(kf_curfp PRIVATE -O3)

  kf_add_cuda_module(cuda_global_kernels
    SOURCES src/cuda_global_kernels.cu src/cuda_global_kernels_bindings.cpp
    LIBS    kf_curfp)

  kf_add_cuda_module(cuda_local_kernels
    SOURCES src/cuda_local_kernels.cu src/cuda_local_kernels_bindings.cpp
    LIBS    CUDA::cublas)

  kf_add_cuda_module(cuda_fchl18_kernel
    SOURCES src/cuda_fchl18_kernel.cu
            src/cuda_fchl18_jacobian.cu
            src/cuda_fchl18_hessian.cu
            src/cuda_fchl18_full.cu
            src/cuda_fchl18_kernel_bindings.cpp)

  kf_add_cuda_module(cuda_fchl18_repr
    SOURCES src/cuda_fchl18_repr.cu src/cuda_fchl18_repr_bindings.cpp)

  kf_add_cuda_module(cuda_fchl19_repr
    SOURCES src/cuda_fchl19_repr.cu src/cuda_fchl19_repr_bindings.cpp)

  kf_add_cuda_module(cuda_invdist_repr
    SOURCES src/cuda_invdist_repr.cu src/cuda_invdist_repr_bindings.cpp)

  kf_add_cuda_module(cuda_rff_features
    SOURCES src/cuda_rff_features.cu src/cuda_rff_features_bindings.cpp
    LIBS    kf_curfp)

  kf_add_cuda_module(cuda_solvers
    SOURCES src/cuda_solvers.cu src/cuda_solvers_bindings.cpp
    LIBS    CUDA::cublas CUDA::cusolver)
else()
  message(STATUS "KF_WITH_CUDA=OFF — skipping CUDA kernel extensions")
endif()

# ---- Install -----------------------------------------------------------------
get_property(_kf_modules GLOBAL PROPERTY KF_MODULES)
if(NOT _kf_modules)
  message(FATAL_ERROR "No extension modules were configured to build")
endif()

install(TARGETS ${_kf_modules}
  LIBRARY DESTINATION kernelforge   # Linux/macOS
  RUNTIME DESTINATION kernelforge)  # Windows (.pyd)

if(KF_WITH_CUDA)
  file(GLOB _kf_cuda_stubs CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/python/kernelforge/cuda_*.pyi")
  if(_kf_cuda_stubs)
    install(FILES ${_kf_cuda_stubs} DESTINATION kernelforge)
  endif()
endif()

# The full package installs Python sources via wheel.packages; companion mode
# only drops CUDA extension modules into an existing kernelforge/ install.
if(NOT KF_CUDA_ONLY)
  install(FILES python/kernelforge/__init__.py DESTINATION kernelforge)
endif()
