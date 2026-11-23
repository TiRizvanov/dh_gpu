# RI-PT2 energy and gradient intermediates of double-hybrid DFT: GPU code and CPU reference.
#
#   make                  GPU build for the V100 nodes (sm_70), compile on the head node
#   make dh_gpu_debug     -G -g build for cuda-gdb and compute-sanitizer (never time it)
#   make dh_cpu           CPU reference with OpenMP
#   make dh_cpu_blas      the same with BLAS and LAPACK for the matrix products and solves, e.g. MKL:
#                         make dh_cpu_blas BLAS_CFLAGS="-DUSE_MKL -I$MKL/include" BLAS_LIBS="-L$MKL/lib -lmkl_rt"
#                         (default: OpenBLAS, -lopenblas)
#   make test             dh_cpu on the small systems, with one and with many auxiliary batches:
#                         a quick check without a GPU
#   make test-regressions driver and batch-script checks (Python 3, no GPU needed)
#   make clean

SHELL := /bin/bash -o pipefail

CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
ARCH = -gencode arch=compute_70,code=sm_70
NVCCFLAGS = -O3 -std=c++17 $(ARCH) -Wno-deprecated-gpu-targets -lineinfo --ptxas-options=-v -Xcompiler -Wall
NVCC_DEBUG_FLAGS = -O0 -g -G -std=c++17 $(ARCH) -Wno-deprecated-gpu-targets
GPU_LIBS = -lcublas -lcusolver

CXXFLAGS = -O3 -std=c++17 -Wall -Wextra
BLAS_CFLAGS ?=
BLAS_LIBS ?= -lopenblas
OMPFLAGS = -fopenmp
ifeq ($(shell uname -s),Darwin)
# Apple clang has no OpenMP runtime of its own: brew install libomp
LIBOMP := $(shell brew --prefix libomp 2>/dev/null)
OMPFLAGS = -Xpreprocessor -fopenmp -I$(LIBOMP)/include -L$(LIBOMP)/lib -lomp
endif

HEADERS = $(wildcard src/*.h)
HOST_SRC = src/system.cpp src/harness.cpp
GPU_SRC = src/dh_gpu.cu src/int2c.cu src/int3c.cu src/pt2.cu
CPU_SRC = src/dh_cpu.cpp src/linalg_cpu.cpp
SMALL_SYSTEMS = data/water1_def2svp_mp2 data/water1_def2svp_b2plyp data/water4_def2svp_b2plyp
# Small enough that the small systems split into many auxiliary batches.
TINY_BATCH_MB = 0.05

.PHONY: test test-regressions clean

dh_gpu: $(GPU_SRC) $(HOST_SRC) $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(GPU_SRC) $(HOST_SRC) $(GPU_LIBS) -o $@ 2>&1 | tee make.out

dh_gpu_debug: $(GPU_SRC) $(HOST_SRC) $(HEADERS)
	$(NVCC) $(NVCC_DEBUG_FLAGS) $(GPU_SRC) $(HOST_SRC) $(GPU_LIBS) -o $@

dh_cpu: $(CPU_SRC) $(HOST_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) $(CPU_SRC) $(HOST_SRC) $(OMPFLAGS) -o $@

dh_cpu_blas: $(CPU_SRC) $(HOST_SRC) $(HEADERS)
	$(CXX) $(CXXFLAGS) -DCPU_BLAS $(BLAS_CFLAGS) $(CPU_SRC) $(HOST_SRC) $(OMPFLAGS) $(BLAS_LIBS) -o $@

test: dh_cpu
	for d in $(SMALL_SYSTEMS); do \
	    ./dh_cpu $$d | tail -n 1 || exit 1; \
	    ./dh_cpu $$d --batch-mb $(TINY_BATCH_MB) | tail -n 1 || exit 1; \
	done

test-regressions:
	CXX="$(CXX)" python3 tests/test_regressions.py

clean:
	rm -f dh_gpu dh_gpu_debug dh_cpu dh_cpu_blas make.out
