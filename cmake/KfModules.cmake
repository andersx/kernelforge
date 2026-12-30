# Helpers that define KernelForge extension modules.
#
#   kf_add_cpp_module(<name> SOURCES <core...> BINDINGS <bindings...>)
#       CPU module: an OBJECT library kf_<name> with the (pybind-free) core
#       sources, compiled with optimisation flags + BLAS + OpenMP, and a
#       pybind11 module <name> built from the binding sources.
#
#   kf_add_cuda_module(<name> [NO_FAST_MATH] SOURCES <src...> [LIBS <libs...>])
#       CUDA/Torch module <name> (C++20, Torch headers first, fast-math nvcc unless
#       NO_FAST_MATH is given).
#
# Every module is appended to the global property KF_MODULES, which drives the
# install() rules in the top-level CMakeLists.txt.

option(KF_USE_NATIVE "Enable -march/-mcpu=native style flags" OFF)

set_property(GLOBAL PROPERTY KF_MODULES "")

function(kf_apply_cxx_flags tgt)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # -mcpu=native is ARM-oriented; on x86 GCC it does NOT select the host ISA
    # the way -march=native does.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64|armv7")
      set(_native -mcpu=native -mtune=native)
    else()
      set(_native -march=native -mtune=native)
    endif()
    target_compile_options(${tgt} PRIVATE
      -O3 -ffast-math -ftree-vectorize
      "$<$<BOOL:${KF_USE_NATIVE}>:${_native}>")
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Intel|IntelLLVM")
    target_compile_options(${tgt} PRIVATE
      -O3 -ffast-math
      "$<$<BOOL:${KF_USE_NATIVE}>:-xHost>")
  endif()
endfunction()

function(_kf_register_module name)
  set_property(GLOBAL APPEND PROPERTY KF_MODULES ${name})
endfunction()

function(kf_add_cpp_module name)
  cmake_parse_arguments(ARG "" "" "SOURCES;BINDINGS" ${ARGN})
  set(obj kf_${name})

  add_library(${obj} OBJECT ${ARG_SOURCES})
  target_include_directories(${obj} PRIVATE ${KF_SRC_DIR})
  target_link_libraries(${obj} PRIVATE kf_blas OpenMP::OpenMP_CXX)
  kf_apply_cxx_flags(${obj})

  # Bindings are deliberately NOT built with -ffast-math: it may elide the
  # isfinite/isnan input checks done there.
  pybind11_add_module(${name} MODULE ${ARG_BINDINGS} $<TARGET_OBJECTS:${obj}>)
  target_include_directories(${name} PRIVATE ${KF_SRC_DIR})
  target_link_libraries(${name} PRIVATE kf_blas OpenMP::OpenMP_CXX)
  _kf_register_module(${name})
endfunction()

function(kf_add_cuda_module name)
  cmake_parse_arguments(ARG "NO_FAST_MATH" "" "SOURCES;LIBS" ${ARGN})

  pybind11_add_module(${name} MODULE ${ARG_SOURCES})
  # Torch include dirs must precede the standalone pybind11 headers so that
  # torch/extension.h's bundled pybind11 wins the header-guard race.
  target_include_directories(${name} BEFORE PRIVATE ${TORCH_INCLUDE_DIRS} ${KF_SRC_DIR})
  target_link_libraries(${name} PRIVATE
    "${TORCH_LIBRARIES}" "${KF_LIBTORCH_PYTHON}" ${ARG_LIBS})
  # Torch headers require C++20 (host and device). CPU-only modules stay C++17.
  set_target_properties(${name} PROPERTIES
    CXX_STANDARD 20
    CUDA_STANDARD 20
    CUDA_STANDARD_REQUIRED ON
    # Torch injects nvcc arch flags via TORCH_CUDA_ARCH_LIST and ignores
    # CMAKE_CUDA_ARCHITECTURES; disable CMake's own emission to avoid
    # duplicate fatbin generation.
    CUDA_ARCHITECTURES OFF)
  target_compile_definitions(${name} PRIVATE KF_TORCH_BUILD_VERSION="${KF_TORCH_VERSION}")
  if(ARG_NO_FAST_MATH)
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>)
  else()
    target_compile_options(${name} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>
      $<$<COMPILE_LANGUAGE:CXX>:-O3>)
  endif()
  _kf_register_module(${name})
endfunction()
