# PyTorch + CUDA toolkit discovery for the optional CUDA extensions.
#
# Outputs: Torch targets/variables, CUDA::cublas / CUDA::cusolver,
#          KF_LIBTORCH_PYTHON (path to libtorch_python), KF_TORCH_VERSION.

# scikit-build-core builds use an isolated Python that may lack torch. Try the
# project venv first, then the build Python, then common venv/conda locations.
set(_kf_torch_prefix "")
foreach(_kf_py
    "${CMAKE_SOURCE_DIR}/.venv/bin/python"
    "${Python_EXECUTABLE}"
    "$ENV{VIRTUAL_ENV}/bin/python"
    "$ENV{CONDA_PREFIX}/bin/python")
  if(EXISTS "${_kf_py}" AND NOT _kf_torch_prefix)
    execute_process(
      COMMAND "${_kf_py}" -c "import torch; print(torch.utils.cmake_prefix_path)"
      OUTPUT_VARIABLE _kf_torch_prefix
      OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _kf_torch_rc
      ERROR_QUIET)
    if(NOT _kf_torch_rc EQUAL 0)
      set(_kf_torch_prefix "")
    endif()
  endif()
endforeach()

if(NOT _kf_torch_prefix)
  message(FATAL_ERROR
    "KF_WITH_CUDA=ON but PyTorch was not found. "
    "Install torch in the project venv (or set CMAKE_PREFIX_PATH), "
    "or build with -DKF_WITH_CUDA=OFF.")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${_kf_torch_prefix}")
find_package(Torch REQUIRED)
set(KF_TORCH_VERSION "${Torch_VERSION}")

# Find CUDAToolkit *after* Torch: Torch's Caffe2 cuda.cmake re-runs FindCUDA /
# FindCUDAToolkit and can drop CUDA::cusolver on CUDA 13 manylinux images.
# Clear the previous result and re-resolve with the components we link.
unset(CUDAToolkit_FOUND)
unset(CUDA_cusolver_LIBRARY CACHE)
unset(CUDA_cublas_LIBRARY CACHE)
unset(CUDA_cublasLt_LIBRARY CACHE)
unset(CUDA_cudart_LIBRARY CACHE)
unset(CUDA_nvrtc_LIBRARY CACHE)
if(DEFINED ENV{CUDA_HOME} AND NOT "$ENV{CUDA_HOME}" STREQUAL "")
  set(CUDAToolkit_ROOT "$ENV{CUDA_HOME}")
elseif(EXISTS "/usr/local/cuda")
  set(CUDAToolkit_ROOT "/usr/local/cuda")
endif()
find_package(CUDAToolkit REQUIRED COMPONENTS cudart cublas cusolver nvrtc)
if(NOT TARGET CUDA::cusolver)
  message(FATAL_ERROR
    "find_package(CUDAToolkit) succeeded but CUDA::cusolver is missing. "
    "Install cuda-libraries-devel for this CUDA toolkit.")
endif()
if(NOT TARGET CUDA::cublasLt)
  message(FATAL_ERROR
    "find_package(CUDAToolkit) succeeded but CUDA::cublasLt is missing. "
    "Install libcublas-devel for this CUDA toolkit.")
endif()

# cuBLAS FP64 fixed-point emulation controls arrived in CUDA 13.1 (Ozaki-II in
# cuBLAS >= 13.7 / CUDA 13.4 at runtime). Guard compilation so CUDA 12 builds
# still succeed without Ozaki support.
if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "13.1")
  set(KF_CURFP_HAS_OZAKI ON)
else()
  set(KF_CURFP_HAS_OZAKI OFF)
endif()

# libtorch_python provides the pybind11 type_caster<at::Tensor> specialisations;
# without it the modules fail to load at runtime.
find_library(KF_LIBTORCH_PYTHON torch_python
  PATHS "${TORCH_INSTALL_PREFIX}/lib"
  NO_DEFAULT_PATH
  REQUIRED)

message(STATUS
  "CUDA ${CMAKE_CUDA_COMPILER_VERSION} + Torch ${KF_TORCH_VERSION} "
  "(cuRFP Ozaki-II: ${KF_CURFP_HAS_OZAKI}) — building CUDA extensions")
