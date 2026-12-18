CXX=g++ # requires g++-9 or newer / icpc (with gcc compatibility 9 or newer) / clang++ with llvm-10 or newer
CXXFLAGS = -std=c++17 -fopenmp -Wall -Wfloat-conversion # need C++17 and OpenMP

#Optional flags
DEBUG ?= 0
ifeq ($(DEBUG), 1)
	CXXFLAGS += -O0 -fsanitize=address,leak,undefined,pointer-compare,pointer-subtract,float-divide-by-zero,float-cast-overflow -fno-sanitize-recover=all -fstack-protector # debug build
	CXXFLAGS += -DSCTL_MEMDEBUG # Enable memory checks
else
	CXXFLAGS += -O3 -march=native -DNDEBUG # release build
endif

OS = $(shell uname -s)
ifeq "$(OS)" "Darwin"
	CXXFLAGS += -g -rdynamic # for stack trace
else
	CXXFLAGS += -gdwarf-4 -g -rdynamic # for stack trace
	CXXFLAGS += -ldl # dladdr(), for glibc < 2.34
endif

# AVX-512-FP16 of -march=native (Sapphire Rapids), which binutils before 2.38 can't assemble; x86 only
ifneq ($(shell $(CXX) -mno-avx512fp16 -x c++ -fsyntax-only /dev/null 2>/dev/null && echo ok),)
	CXXFLAGS += -mno-avx512fp16
endif

CXXFLAGS += -DSCTL_GLOBAL_MEM_BUFF=0 # Global memory buffer size in MB

CXXFLAGS += -DSCTL_PROFILE=5 -DSCTL_VERBOSE # Enable profiling
CXXFLAGS += -DSCTL_SIG_HANDLER # Enable SCTL stack trace

# Enable quadruple precision, if the compiler has __float128 (x86, or GCC on Apple silicon)
ifneq ($(shell echo '__float128 x;' | $(CXX) -x c++ -fsyntax-only - 2>/dev/null && echo ok),)
	CXXFLAGS += -DSCTL_QUAD_T=__float128
endif

#CXXFLAGS += -DSCTL_MAX_DEPTH=20 # Morton/Tree depth limit

#CXXFLAGS += -DSCTL_HAVE_MPI #use MPI

#CXXFLAGS += -DSCTL_COMM_PTRACER # allow direct reads; exposes rank memory to the same user
#CXXFLAGS += -DSCTL_COMM_NO_DIRECT # disable direct reads (overrides the above)

CXXFLAGS += -lblas -DSCTL_HAVE_BLAS # use BLAS
CXXFLAGS += -llapack -DSCTL_HAVE_LAPACK # use LAPACK
#CXXFLAGS += -qmkl -DSCTL_HAVE_BLAS -DSCTL_HAVE_LAPACK -DSCTL_HAVE_FFTW3_MKL # use MKL BLAS, LAPACK and FFTW (Intel compiler)
#CXXFLAGS += -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -DSCTL_HAVE_BLAS -DSCTL_HAVE_LAPACK # use MKL BLAS and LAPACK (non-Intel compiler)

CXXFLAGS += -lfftw3_omp -DSCTL_FFTW_THREADS
CXXFLAGS += -lfftw3 -DSCTL_HAVE_FFTW
CXXFLAGS += -lfftw3f -DSCTL_HAVE_FFTWF
CXXFLAGS += -lfftw3l -DSCTL_HAVE_FFTWL

#CXXFLAGS += -lmvec -lm -DSCTL_HAVE_LIBMVEC
#CXXFLAGS += -DSCTL_HAVE_SVML

#CXXFLAGS += -I$(LIBXSMM_DIR)/include -L$(LIBXSMM_DIR)/lib -l:libxsmm.a -lpthread -lrt -ldl -lm -DSCTL_HAVE_LIBXSMM # use LIBXSMM on Linux
#CXXFLAGS += -I$(LIBXSMM_DIR)/include -L$(LIBXSMM_DIR)/lib -lxsmm -lpthread -ldl -lm -DSCTL_HAVE_LIBXSMM # use LIBXSMM on macOS

#CXXFLAGS += -I${PETSC_DIR}/include -I${PETSC_DIR}/../include -DSCTL_HAVE_PETSC
#LDLIBS += -L${PETSC_DIR}/lib -lpetsc

#PVFMM_INC_DIR = ../include
#CXXFLAGS += -DSCTL_HAVE_PVFMM -I$(PVFMM_INC_DIR)

RM = rm -f
MKDIRS = mkdir -p

BINDIR = ./bin
SRCDIR = ./src
OBJDIR = ./obj
INCDIR = ./include

TARGET_BIN = \
       $(BINDIR)/test \
       $(BINDIR)/test-comm \
       $(BINDIR)/test-boundary_integral \
       $(BINDIR)/test-cheb_utils \
       $(BINDIR)/test-fft-fallback \
       $(BINDIR)/test-function-table \
       $(BINDIR)/test-generic-kernel \
       $(BINDIR)/test-intrin-wrapper \
       $(BINDIR)/test-iterator \
       $(BINDIR)/test-kernel_functions \
       $(BINDIR)/test-lagrange-interp \
       $(BINDIR)/test-mat_utils \
       $(BINDIR)/test-math_utils \
       $(BINDIR)/test-matrix \
       $(BINDIR)/test-mem_mgr \
       $(BINDIR)/test-morton \
       $(BINDIR)/test-ompUtils \
       $(BINDIR)/test-permutation \
       $(BINDIR)/test-profile \
       $(BINDIR)/test-static-array \
       $(BINDIR)/test-vector \
       $(BINDIR)/test-vtudata \
       $(BINDIR)/test-fft \
       $(BINDIR)/test-fmm \
       $(BINDIR)/test-gmres \
       $(BINDIR)/test-linear-solver \
       $(BINDIR)/test-ode-solver \
       $(BINDIR)/test-pt-tree \
       $(BINDIR)/test-sort-scatter \
       $(BINDIR)/test-quadrule \
       $(BINDIR)/test-sph-harm \
       $(BINDIR)/test-tensor \
       $(BINDIR)/test-vec \
       $(BINDIR)/test-scratch-pool \
       $(BINDIR)/test-scratch-pool-perf \
       $(BINDIR)/test-small-gemm \
	   $(BINDIR)/test-quad-elem

.PHONY: all gpu test clean

all : $(TARGET_BIN)

$(BINDIR)/%: $(OBJDIR)/%.o
	-@$(MKDIRS) $(dir $@)
	$(CXX) $^ $(CXXFLAGS) $(LDLIBS) -o $@
ifeq "$(OS)" "Darwin"
	/usr/bin/dsymutil $@ -o $@.dSYM
endif

# link-only flags of CXXFLAGS, left out of compiles (clang warns of them)
LINK_ONLY_FLAGS = -l% -L% -Wl,% -rdynamic

$(OBJDIR)/%.o: $(SRCDIR)/%.cpp
	-@$(MKDIRS) $(dir $@)
	$(CXX) $(filter-out $(LINK_ONLY_FLAGS),$(CXXFLAGS)) -MMD -MP -I$(INCDIR) -c $< -o $@

# header dependencies (-MMD -MP)
-include $(wildcard $(OBJDIR)/*.d)

# keep the objects, which the dependency files name
.SECONDARY: $(patsubst $(BINDIR)/%,$(OBJDIR)/%.o,$(TARGET_BIN))

# GPU tree (opt-in)
#   make gpu                                            # CUDA with CUDA-aware MPI
#   make gpu GPU_BACKEND=HIP GPU_ARCH=gfx942            # AMD ROCm with GPU-aware MPI
GPU_BACKEND ?= CUDA
GPU_ARCH ?= native
GPU_COMMON_FLAGS = -std=c++17 -O3 -DSCTL_MAX_DEPTH=20

ifeq ($(GPU_BACKEND),CUDA)
NVCC = nvcc -ccbin mpicxx
NVCCFLAGS = -x cu $(GPU_COMMON_FLAGS) -arch=$(GPU_ARCH) -rdc=true -Xcompiler "-fopenmp" \
            -DSCTL_HAVE_MPI -DTHRUST_HOST_SYSTEM=THRUST_HOST_SYSTEM_OMP
NVCCLIBS = -ldl
GPU_COMPILE = $(NVCC) $(NVCCFLAGS)
GPU_LIBS = $(NVCCLIBS)
GPU_BINDIR = $(BINDIR)
else ifeq ($(GPU_BACKEND),HIP)
HIPCC = hipcc
ROCM_PATH ?= /opt/rocm
GPU_MPI ?= 1
# Keep OpenMP for SCTL's host loops and use rocThrust's default CPP host backend.
HIPCCFLAGS = -x hip $(GPU_COMMON_FLAGS) --offload-arch=$(GPU_ARCH) -fopenmp
GPU_COMPILE = $(HIPCC) $(HIPCCFLAGS)
GPU_LIBS = -Wl,-rpath,$(ROCM_PATH)/lib -ldl
GPU_BINDIR = $(BINDIR)/hip-$(GPU_ARCH)
ifeq ($(GPU_MPI),1)
MPICXX ?= mpicxx
MPI_CXXFLAGS ?= $(shell $(MPICXX) --showme:compile)
MPI_LIBS ?= $(shell $(MPICXX) --showme:link)
GPU_COMPILE := $(GPU_COMPILE) -DSCTL_HAVE_MPI $(MPI_CXXFLAGS)
GPU_LIBS := $(GPU_LIBS) $(MPI_LIBS)
GPU_BINDIR := $(GPU_BINDIR)-mpi
endif
else
$(error Unsupported GPU_BACKEND '$(GPU_BACKEND)'. Choose CUDA or HIP)
endif

GPU_BIN = \
       $(GPU_BINDIR)/test-device-scratch \
       $(GPU_BINDIR)/test-gpu-tree \
       $(GPU_BINDIR)/test-gpu-sort-scatter \
       $(GPU_BINDIR)/example-gpu-tree

gpu: $(GPU_BIN)

GPU_DEPS = $(wildcard $(INCDIR)/*.hpp $(INCDIR)/sctl/*.hpp $(INCDIR)/sctl/*.txx \
                      $(INCDIR)/sctl/experimental/*.hpp $(INCDIR)/sctl/experimental/*.txx)

$(GPU_BINDIR)/%: $(SRCDIR)/%.cu $(GPU_DEPS) Makefile
	-@$(MKDIRS) $(dir $@)
	$(GPU_COMPILE) -I$(INCDIR) $< $(GPU_LIBS) -o $@

test: $(TARGET_BIN)
	./$(BINDIR)/test
	./$(BINDIR)/test-comm
	./$(BINDIR)/test-boundary_integral
	./$(BINDIR)/test-cheb_utils
	./$(BINDIR)/test-fft-fallback
	./$(BINDIR)/test-function-table
	./$(BINDIR)/test-generic-kernel
	./$(BINDIR)/test-intrin-wrapper
	./$(BINDIR)/test-iterator
	./$(BINDIR)/test-kernel_functions
	./$(BINDIR)/test-lagrange-interp
	./$(BINDIR)/test-mat_utils
	./$(BINDIR)/test-math_utils
	./$(BINDIR)/test-matrix
	./$(BINDIR)/test-mem_mgr
	./$(BINDIR)/test-morton
	./$(BINDIR)/test-ompUtils
	./$(BINDIR)/test-permutation
	./$(BINDIR)/test-profile
	./$(BINDIR)/test-static-array
	./$(BINDIR)/test-vector
	./$(BINDIR)/test-vtudata
	./$(BINDIR)/test-fft
	./$(BINDIR)/test-fmm
	./$(BINDIR)/test-gmres
	./$(BINDIR)/test-linear-solver
	./$(BINDIR)/test-ode-solver
	./$(BINDIR)/test-pt-tree
	./$(BINDIR)/test-sort-scatter
	./$(BINDIR)/test-quadrule
	./$(BINDIR)/test-sph-harm
	./$(BINDIR)/test-tensor
	./$(BINDIR)/test-vec
	./$(BINDIR)/test-scratch-pool
	./$(BINDIR)/test-small-gemm
	./$(BINDIR)/test-quad-elem

clean:
	$(RM) -r $(BINDIR)/* $(OBJDIR)/*
	$(RM) *~ */*~ */*/*~
