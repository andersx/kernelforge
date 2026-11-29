# BLAS / LAPACK backend detection.
#
# Inputs:  KF_BLAS_VENDOR (AUTO | MKL | OpenBLAS), KF_BLAS_ILP64 (BOOL)
# Outputs: interface target kf_blas, variable KF_BLAS_BACKEND
#
# Apple always uses Accelerate. Elsewhere AUTO tries MKL first, then falls back
# to OpenBLAS / generic BLAS via FindBLAS.

set(KF_BLAS_VENDOR "AUTO" CACHE STRING "BLAS vendor: AUTO, MKL, OpenBLAS")
set_property(CACHE KF_BLAS_VENDOR PROPERTY STRINGS AUTO MKL OpenBLAS)

if(KF_BLAS_ILP64)
  add_compile_definitions(KF_BLAS_ILP64)
endif()

# Configure MKL threading/interface for the active compiler.
function(_kf_configure_mkl)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Intel|IntelLLVM")
    set(MKL_THREADING intel_thread PARENT_SCOPE)  # Intel OpenMP (libiomp5)
  else()
    set(MKL_THREADING gnu_thread PARENT_SCOPE)    # GNU OpenMP (libgomp)
  endif()
  set(MKL_LINK dynamic PARENT_SCOPE)
  if(KF_BLAS_ILP64)
    set(MKL_INTERFACE ilp64 PARENT_SCOPE)
  else()
    set(MKL_INTERFACE lp64 PARENT_SCOPE)
  endif()
endfunction()

# Locate the ILP64 OpenBLAS include directory (cblas.h with 64-bit ints).
function(_kf_find_openblas_ilp64_includes)
  find_package(PkgConfig QUIET)
  if(PKG_CONFIG_FOUND)
    pkg_check_modules(OPENBLAS64 QUIET openblas64)
  endif()
  if(OPENBLAS64_FOUND)
    set(KF_OPENBLAS_INCLUDES ${OPENBLAS64_INCLUDE_DIRS} PARENT_SCOPE)
    set(KF_OPENBLAS_SOURCE "pkg-config" PARENT_SCOPE)
    return()
  endif()
  find_path(KF_OPENBLAS_INCLUDE cblas.h
    PATHS
      /usr/include/${CMAKE_LIBRARY_ARCHITECTURE}/openblas64-pthread
      /usr/include/${CMAKE_LIBRARY_ARCHITECTURE}/openblas64
      /usr/include/openblas64
    NO_DEFAULT_PATH)
  if(KF_OPENBLAS_INCLUDE)
    set(KF_OPENBLAS_INCLUDES ${KF_OPENBLAS_INCLUDE} PARENT_SCOPE)
    set(KF_OPENBLAS_SOURCE "fallback" PARENT_SCOPE)
  endif()
endfunction()

if(APPLE)
  find_library(ACCELERATE Accelerate REQUIRED)
  set(KF_BLAS_BACKEND "Accelerate")
  set(KF_BLAS_LIBS ${ACCELERATE})
  message(STATUS "BLAS backend: Accelerate (Apple)")
elseif(KF_BLAS_VENDOR STREQUAL "MKL" OR KF_BLAS_VENDOR STREQUAL "AUTO")
  _kf_configure_mkl()
  list(PREPEND CMAKE_PREFIX_PATH /opt/intel/oneapi/mkl/latest)
  find_package(MKL QUIET)
  if(MKL_FOUND)
    add_compile_definitions(KF_USE_MKL)
    set(KF_BLAS_BACKEND "MKL")
    set(KF_BLAS_LIBS MKL::MKL)
    message(STATUS "BLAS backend: Intel MKL (${MKL_INTERFACE}, ${MKL_THREADING})")
  elseif(KF_BLAS_VENDOR STREQUAL "MKL")
    message(FATAL_ERROR "Intel MKL explicitly requested but not found.")
  endif()
endif()

# Fallback: OpenBLAS / generic BLAS.
if(NOT DEFINED KF_BLAS_BACKEND)
  if(KF_BLAS_VENDOR STREQUAL "OpenBLAS")
    set(BLA_VENDOR OpenBLAS)
  endif()
  if(KF_BLAS_ILP64)
    set(BLA_SIZEOF_INTEGER 8)
  endif()
  find_package(BLAS REQUIRED)
  set(KF_BLAS_BACKEND "OpenBLAS")
  set(KF_BLAS_LIBS BLAS::BLAS)
  # conda-forge splits Fortran BLAS (libblas) from CBLAS (libcblas).
  find_library(KF_CBLAS_LIBRARY NAMES cblas)
  if(KF_CBLAS_LIBRARY)
    list(APPEND KF_BLAS_LIBS ${KF_CBLAS_LIBRARY})
    message(STATUS "CBLAS library: ${KF_CBLAS_LIBRARY}")
  endif()
  find_library(KF_LAPACK_LIBRARY NAMES lapack)
  if(KF_LAPACK_LIBRARY)
    list(APPEND KF_BLAS_LIBS ${KF_LAPACK_LIBRARY})
    message(STATUS "LAPACK library: ${KF_LAPACK_LIBRARY}")
  endif()
  message(STATUS "BLAS backend: OpenBLAS/generic BLAS")

  # openblas_get/set_num_threads only exist when OpenBLAS is really linked
  # (conda-forge often provides netlib libblas instead).
  if(KF_BLAS_VENDOR STREQUAL "OpenBLAS" OR BLAS_LIBRARIES MATCHES "[Oo]pen[Bb][Ll][Aa][Ss]")
    add_compile_definitions(KF_HAVE_OPENBLAS_THREADS)
  endif()

  if(KF_BLAS_ILP64)
    _kf_find_openblas_ilp64_includes()
    if(DEFINED KF_OPENBLAS_INCLUDES)
      message(STATUS "ILP64 OpenBLAS include dir (${KF_OPENBLAS_SOURCE}): ${KF_OPENBLAS_INCLUDES}")
    endif()
  endif()
endif()

add_library(kf_blas INTERFACE)
target_link_libraries(kf_blas INTERFACE ${KF_BLAS_LIBS})
if(DEFINED KF_OPENBLAS_INCLUDES)
  target_include_directories(kf_blas SYSTEM INTERFACE ${KF_OPENBLAS_INCLUDES})
endif()
