# KernelForge developer Makefile.
#
#   make install BLAS=mkl ILP64=1 CUDA=1     # parameterised editable install
#   make install-linux-mkl-ilp64             # named shortcuts (see below)
#   make test | test-fast | check | check-ci | format | lint | typecheck | tidy
#
# BLAS:   auto (MKL if found, else OpenBLAS/generic) | mkl | openblas
# ILP64:  1 = 64-bit BLAS integers, 0 = LP64
# CUDA:   1 = also build the Torch/CUDA extensions (needs nvcc + CUDA torch)
# NATIVE: 1 = -march=native
# CC_BIN / CXX_BIN: host compilers (default gcc / g++)

.PHONY: all environment install \
	install-linux install-linux-ilp64 install-linux-mkl install-linux-mkl-ilp64 \
	install-linux-openblas install-linux-openblas-ilp64 install-linux-mkl-icpx \
	install-linux-mkl-ilp64-cuda install-macos install-macos-ilp64 \
	wheel-cpu wheel-cuda demo-cuda-wheels \
	test test-fast test-cuda test-notebooks check check-ci lint format format-python format-cpp \
	format-check-cpp tidy typecheck clean

PYTHON_VERSION ?= 3.14
EXTRAS ?= test,dev,ase
BLAS ?= auto
ILP64 ?= 1
CUDA ?= 0
NATIVE ?= 1
CC_BIN ?= gcc
CXX_BIN ?= g++
CLANG_FORMAT ?= uvx --from clang-format==19.1.6 clang-format
CLANG_TIDY ?= uvx --from clang-tidy==19.1.0 clang-tidy
# `uv run` would re-sync (and silently rebuild without CMAKE_ARGS, e.g. dropping CUDA)
# after pyproject edits; run tools against the environment built by `make install`.
UV_RUN ?= uv run --no-sync
NPROC := $(shell nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || printf 1)

CPP_SOURCES = $(shell find src \( -name '*.cpp' -o -name '*.hpp' -o -name '*.h' \) -print)
CUDA_SOURCES = $(shell find src \( -name '*.cu' -o -name '*.cuh' \) -print)
PY_PATHS = python/ tests/ examples/ tools/ packaging/

# ---- CMake arguments derived from the variables above -------------------------
CMAKE_ARGS_BASE :=
ifeq ($(BLAS),mkl)
CMAKE_ARGS_BASE += -DKF_BLAS_VENDOR=MKL
else ifeq ($(BLAS),openblas)
CMAKE_ARGS_BASE += -DKF_BLAS_VENDOR=OpenBLAS
endif
ifeq ($(ILP64),1)
CMAKE_ARGS_BASE += -DKF_BLAS_ILP64=ON
endif
ifeq ($(NATIVE),1)
CMAKE_ARGS_BASE += -DKF_USE_NATIVE=ON
endif
CCACHE_ENV :=
ifneq ($(shell command -v ccache 2>/dev/null),)
CMAKE_ARGS_BASE += -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
# Disable CWD hashing and normalize paths under $(CURDIR) so ccache hits across
# clean/ephemeral build dirs and sibling checkouts; ignore unpacked header mtimes.
CCACHE_ENV := CCACHE_NOHASHDIR=1 CCACHE_BASEDIR="$(CURDIR)" CCACHE_SLOPPINESS=include_file_mtime,include_file_ctime
endif
ifneq ($(shell command -v ninja 2>/dev/null),)
CMAKE_ARGS_BASE += -G Ninja
endif
CUDA_CMAKE_ARGS := -DKF_WITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
BUILD_DIR := build/$(BLAS)-ilp64_$(ILP64)-cuda_$(CUDA)-native_$(NATIVE)

# Probe the local GPU arch only inside CUDA recipes (never at parse time).
TORCH_ARCH_PROBE = $${TORCH_CUDA_ARCH_LIST:-$$($(UV_RUN) python -c "import torch; print('%d.%d' % torch.cuda.get_device_capability(0))" 2>/dev/null || echo 12.0)}

define ensure_build_deps
	@uv pip install 'scikit-build-core>=0.9' 'setuptools-scm>=8' pybind11
endef

define require_cuda_torch
	@uv pip install 'torch>=2.2' || { echo "error: could not install torch (needed for CUDA=1)."; exit 1; }
	@$(UV_RUN) python -c "import torch; assert torch.cuda.is_available(), 'torch.cuda is not available'" || { \
	  echo "error: torch imported but CUDA is unavailable (check driver / torch CUDA build)."; exit 1; }
endef

all: environment

environment:
	uv venv --python $(PYTHON_VERSION)
	uv pip install 'scikit-build-core>=0.9' 'setuptools-scm>=8' pybind11

# ---- Install --------------------------------------------------------------------
install:
	$(ensure_build_deps)
ifeq ($(CUDA),1)
	$(require_cuda_torch)
	$(CCACHE_ENV) SKBUILD_BUILD_DIR="$(BUILD_DIR)" \
	CC=$(CC_BIN) CXX=$(CXX_BIN) CUDA_HOME="$${CUDA_HOME:-/usr/local/cuda}" PATH="$${CUDA_HOME:-/usr/local/cuda}/bin:$${PATH}" \
	TORCH_CUDA_ARCH_LIST="$(TORCH_ARCH_PROBE)" CMAKE_BUILD_PARALLEL_LEVEL="$(NPROC)" \
	CMAKE_ARGS="$(CMAKE_ARGS_BASE) $(CUDA_CMAKE_ARGS)" \
	uv pip install --no-build-isolation-package kernelforge -e .[$(EXTRAS)] --verbose
else
	$(CCACHE_ENV) SKBUILD_BUILD_DIR="$(BUILD_DIR)" \
	CC=$(CC_BIN) CXX=$(CXX_BIN) CMAKE_BUILD_PARALLEL_LEVEL="$(NPROC)" \
	CMAKE_ARGS="$(CMAKE_ARGS_BASE)" \
	uv pip install --no-build-isolation-package kernelforge -e .[$(EXTRAS)] --verbose
endif

# Named shortcuts (kept for muscle memory and docs).
install-linux:                ; $(MAKE) install BLAS=auto ILP64=0
install-linux-ilp64:          ; $(MAKE) install BLAS=auto ILP64=1
install-linux-mkl:            ; $(MAKE) install BLAS=mkl ILP64=0
install-linux-mkl-ilp64:      ; $(MAKE) install BLAS=mkl ILP64=1
install-linux-openblas:       ; $(MAKE) install BLAS=openblas ILP64=0
install-linux-openblas-ilp64: ; $(MAKE) install BLAS=openblas ILP64=1
install-linux-mkl-icpx:       ; $(MAKE) install BLAS=mkl ILP64=0 CC_BIN=icx CXX_BIN=icpx
install-linux-mkl-ilp64-cuda: ; $(MAKE) install BLAS=mkl ILP64=1 CUDA=1
install-macos:                ; $(MAKE) install ILP64=0 CC_BIN=/opt/homebrew/opt/llvm/bin/clang CXX_BIN=/opt/homebrew/opt/llvm/bin/clang++
install-macos-ilp64:          ; $(MAKE) install ILP64=1 CC_BIN=/opt/homebrew/opt/llvm/bin/clang CXX_BIN=/opt/homebrew/opt/llvm/bin/clang++

# ---- Wheels ---------------------------------------------------------------------
# CPU wheel + companion CUDA wheel into dist/ (split PyPI layout).
wheel-cpu:
	$(CCACHE_ENV) CMAKE_ARGS="$(CMAKE_ARGS_BASE) -DKF_WITH_CUDA=OFF" uv build --wheel -o dist

wheel-cuda:
	$(ensure_build_deps)
	$(UV_RUN) python packaging/kernelforge-cuda/pin_torch.py
	cd packaging/kernelforge-cuda && \
	$(CCACHE_ENV) \
	TORCH_CUDA_ARCH_LIST="$(TORCH_ARCH_PROBE)" CMAKE_BUILD_PARALLEL_LEVEL="$(NPROC)" \
	CMAKE_ARGS="$(CMAKE_ARGS_BASE) $(CUDA_CMAKE_ARGS) -DKF_CUDA_ONLY=ON" \
	uv build --wheel --no-build-isolation --python $(CURDIR)/.venv/bin/python -o ../../dist

# Fresh-venv smoke: CPU wheel + companion wheel -> import every CUDA module.
DEMO_PYTHON ?= $(PYTHON_VERSION)
DEMO_VENV ?= /tmp/kf-cuda-demo-venv
demo-cuda-wheels: wheel-cpu wheel-cuda
	rm -rf $(DEMO_VENV)
	uv venv $(DEMO_VENV) $(if $(DEMO_PYTHON),--python $(DEMO_PYTHON),)
	uv pip install --python $(DEMO_VENV) $$(ls -1 dist/kernelforge-*.whl | grep -v kernelforge_cuda | tail -1)
	# By path: a name lookup skips local dev versions and picks an older PyPI release.
	uv pip install --python $(DEMO_VENV) $$(ls -1 dist/kernelforge_cuda-*.whl | tail -1)
	$(DEMO_VENV)/bin/python packaging/kernelforge-cuda/smoke_imports.py

# ---- Tests ----------------------------------------------------------------------
test:
	$(UV_RUN) pytest

# Matches CI: no slow tests, no tests that need downloaded datasets.
test-fast:
	$(UV_RUN) pytest -m "not slow and not integration"

test-cuda:
	$(UV_RUN) pytest -m "cuda and not slow"

# Execute examples/notebooks/ (needs EXTRAS including notebooks; downloads datasets).
test-notebooks:
	$(UV_RUN) pytest tests/test_notebooks.py

# ---- Code quality ---------------------------------------------------------------
check: format lint typecheck

# Non-mutating variant used by CI.
check-ci: format-check-cpp
	$(UV_RUN) ruff format --check $(PY_PATHS)
	$(UV_RUN) ruff check $(PY_PATHS)
	$(UV_RUN) ty check python/ tests/

lint:
	$(UV_RUN) ruff check $(PY_PATHS)

format: format-python format-cpp

format-python:
	$(UV_RUN) ruff format $(PY_PATHS)
	$(UV_RUN) ruff check --select I --fix $(PY_PATHS)

format-cpp:
	$(CLANG_FORMAT) -i $(CPP_SOURCES) $(CUDA_SOURCES)

format-check-cpp:
	$(CLANG_FORMAT) --dry-run -Werror $(CPP_SOURCES) $(CUDA_SOURCES)

# clang-tidy on CPU sources (C++17). CUDA sources need nvcc/torch flags and are
# checked by the compiler with warnings instead.
tidy:
	$(CLANG_TIDY) $(filter src/core/% src/bindings/cpu/%,$(filter %.cpp,$(CPP_SOURCES))) -- -std=c++17 -Isrc

typecheck:
	$(UV_RUN) ty check python/ tests/

clean:
	rm -rf ./.venv/ ./.ruff_cache/ ./.pytest_cache/ ./build/ ./dist/ ./wheelhouse/
