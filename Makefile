# RCKangaroo Hybrid+SOTA+ Makefile
# Combines GPU+CPU execution with SOTA+ optimizations
# Usage:
#   make clean
#   make SM=86 USE_JACOBIAN=1 PROFILE=release -j
#   ./rckangaroo -cpu 64 -dp 16 -range 84 ...

TARGET := rckangaroo

# Toolchains
CC    := g++
NVCC  := nvcc

# CUDA
CUDA_PATH ?= /usr
SM        ?= 86
USE_JACOBIAN ?= 0
USE_PERSISTENT_KERNELS ?= 0
USE_SOTA_PLUS ?= 0
USE_SEPARATE_HERD_KERNEL ?= 0
USE_LISSAJOUS ?= 0
USE_R2_4V ?= 0
PROFILE   ?= release

# Separate optimization: host vs device
# Host optimizations: aggressive inlining, native arch, link-time optimization, AVX2
# AVX2 flags: -mavx2 -mfma for Xeon E5-2696 v3 (Haswell) and newer
HOST_COPT_release := -O3 -DNDEBUG -ffunction-sections -fdata-sections -march=native -mtune=native -mavx2 -mfma -flto -finline-functions -funroll-loops -fopenmp
HOST_COPT_debug   := -O0 -g -mavx2 -mfma
HOST_COPT := $(HOST_COPT_$(PROFILE))

DEV_COPT_release := -O3
DEV_COPT_debug   := -O0 -g
DEV_COPT := $(DEV_COPT_$(PROFILE))

# Flags
CCFLAGS    := -std=c++17 -I$(CUDA_PATH)/include $(HOST_COPT) -DUSE_JACOBIAN=$(USE_JACOBIAN) -DUSE_PERSISTENT_KERNELS=$(USE_PERSISTENT_KERNELS) -DUSE_SOTA_PLUS=$(USE_SOTA_PLUS) -DUSE_SEPARATE_HERD_KERNEL=$(USE_SEPARATE_HERD_KERNEL) -DUSE_LISSAJOUS=$(USE_LISSAJOUS) -DUSE_R2_4V=$(USE_R2_4V)
# Base NVCC flags (common to all SM architectures)
NVCCFLAGS_COMMON := -std=c++17 $(DEV_COPT) -Xptxas -O3 -Xfatbin=-compress-all -DUSE_JACOBIAN=$(USE_JACOBIAN) -DUSE_PERSISTENT_KERNELS=$(USE_PERSISTENT_KERNELS) -DUSE_SOTA_PLUS=$(USE_SOTA_PLUS) -DUSE_SEPARATE_HERD_KERNEL=$(USE_SEPARATE_HERD_KERNEL) -DUSE_LISSAJOUS=$(USE_LISSAJOUS) -DUSE_R2_4V=$(USE_R2_4V) --use_fast_math -allow-unsupported-compiler -ccbin g++-11

# SM-specific optimizations
ifeq ($(SM),80)
    # SM 8.0 (A100/RTX 3090) - Conservative flags for stability
    # Disable device LTO on SM 80 (can cause illegal memory access)
    NVCCFLAGS := $(NVCCFLAGS_COMMON) -arch=sm_$(SM) --extra-device-vectorization -rdc=true
else ifeq ($(SM),86)
    # SM 8.6 (RTX 3060/3070) - Aggressive cache control + LTO for best code quality
    NVCCFLAGS := $(NVCCFLAGS_COMMON) -arch=sm_$(SM) -Xptxas -dlcm=ca -Xptxas --def-load-cache=ca -Xptxas --def-store-cache=wb -Xptxas=-allow-expensive-optimizations=true --extra-device-vectorization -dlto -rdc=true
else
    # Other architectures - Safe defaults
    NVCCFLAGS := $(NVCCFLAGS_COMMON) -arch=sm_$(SM) --extra-device-vectorization -rdc=true
endif
NVCCXCOMP  := -Xcompiler -ffunction-sections -Xcompiler -fdata-sections

LDFLAGS   := -L$(CUDA_PATH)/lib/x86_64-linux-gnu -lcudart -pthread -lcudadevrt
# NVML for GPU monitoring (temp, watts, utilization) — on by default
# Disable with: make USE_NVML=0
USE_NVML ?= 1
ifneq ($(USE_NVML),0)
    CCFLAGS  += -DUSE_NVML
    LDFLAGS  += -lnvidia-ml
endif

# Sources (including CPU worker, save/resume system, GPU monitoring, and SOTA++ herds)
SRC_CPP := RCKangaroo.cpp GpuKang.cpp CpuKang.cpp CpuKang_JLP.cpp Ec.cpp Lambda.cpp utils.cpp WorkFile.cpp XorFilter.cpp GpuMonitor.cpp GpuHerdManager.cpp zone_mode.cpp

# CUDA sources (including herd kernels)
# RCGpuCore.cu = original baseline (active - collision-free)
# RCGpuCore_PTX.cu = PTX monolithic MulModP build (preserved, had collision errors)
CU_DIR ?= .
SRC_CU := $(wildcard $(CU_DIR)/RCGpuCore_PTX.cu) $(wildcard $(CU_DIR)/GpuHerdKernels.cu)

OBJ_CPP := $(SRC_CPP:.cpp=.o)
OBJ_CU  := $(patsubst %.cu,%.o,$(SRC_CU))

ifeq ($(strip $(OBJ_CU)),)
  $(warning [Makefile] No RCGpuCore.cu found in $(CU_DIR). Building CPU-only.)
  OBJS := $(OBJ_CPP)
else
  OBJS := $(OBJ_CPP) $(OBJ_CU)
endif

.PHONY: all clean print-vars

all: $(TARGET)

$(TARGET): $(OBJS)
	@# Device link step for CUDA
	@# Note: Device LTO disabled due to compatibility issues with CUDA 12.0
	$(NVCC) -arch=sm_$(SM) -dlink -o gpu_dlink.o $(OBJ_CU) -L$(CUDA_PATH)/lib/x86_64-linux-gnu -lcudadevrt
	@# Final host link with device-linked object
	$(CC) $(CCFLAGS) -o $@ $(OBJS) gpu_dlink.o $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CCFLAGS) -c $< -o $@

# Generic CUDA rule (.cu -> .o) with host flags via -Xcompiler
$(CU_DIR)/%.o: $(CU_DIR)/%.cu
	$(NVCC) $(NVCCFLAGS) $(NVCCXCOMP) -c $< -o $@

# Explicit rules for both kernel variants
$(CU_DIR)/RCGpuCore.o: $(CU_DIR)/RCGpuCore.cu RCGpuUtils.h Ec.h defs.h
	$(NVCC) $(NVCCFLAGS) $(NVCCXCOMP) -c $< -o $@

$(CU_DIR)/RCGpuCore_PTX.o: $(CU_DIR)/RCGpuCore_PTX.cu RCGpuUtils.h Ec.h defs.h
	$(NVCC) $(NVCCFLAGS) $(NVCCXCOMP) -c $< -o $@

# Herd kernels compilation
$(CU_DIR)/GpuHerdKernels.o: $(CU_DIR)/GpuHerdKernels.cu GpuHerdManager.h HerdConfig.h RCGpuUtils.h defs.h
	$(NVCC) $(NVCCFLAGS) $(NVCCXCOMP) -c $< -o $@

# Herd manager compilation
GpuHerdManager.o: GpuHerdManager.cpp GpuHerdManager.h HerdConfig.h defs.h utils.h
	$(CC) $(CCFLAGS) -c $< -o $@

# ---- merge_kangs utility ----
# Combines two .kangs DP files into one (deduplicating).
# Build: make merge_kangs
# Usage: ./merge_kangs a.kangs b.kangs combined.kangs
merge_kangs_main.o: merge_kangs.cpp utils.h defs.h
	$(CC) $(CCFLAGS) -c merge_kangs.cpp -o merge_kangs_main.o

utils_merge.o: utils.cpp utils.h defs.h
	$(CC) $(CCFLAGS) -c utils.cpp -o utils_merge.o

Ec_merge.o: Ec.cpp Ec.h defs.h
	$(CC) $(CCFLAGS) -c Ec.cpp -o Ec_merge.o

Lambda_merge.o: Lambda.cpp defs.h
	$(CC) $(CCFLAGS) -c Lambda.cpp -o Lambda_merge.o

merge_kangs: merge_kangs_main.o utils_merge.o Ec_merge.o Lambda_merge.o
	$(CC) $(CCFLAGS) -o merge_kangs merge_kangs_main.o utils_merge.o Ec_merge.o Lambda_merge.o -lpthread

clean:
	rm -f $(OBJ_CPP) $(OBJ_CU) gpu_dlink.o $(TARGET)
	rm -f RCGpuCore_PTX.o RCGpuCore.o
	rm -f merge_kangs_main.o utils_merge.o Ec_merge.o Lambda_merge.o merge_kangs

print-vars:
	@echo "CUDA_PATH=$(CUDA_PATH)"
	@echo "SM=$(SM)"
	@echo "USE_JACOBIAN=$(USE_JACOBIAN)"
	@echo "PROFILE=$(PROFILE)"
	@echo "SRC_CPP=$(SRC_CPP)"
	@echo "CU_DIR=$(CU_DIR)"
	@echo "SRC_CU=$(SRC_CU)"
	@echo "OBJ_CPP=$(OBJ_CPP)"
	@echo "OBJ_CU=$(OBJ_CU)"
	@echo "OBJS=$(OBJS)"
	@echo "NVCCFLAGS=$(NVCCFLAGS)"
	@echo "NVCCXCOMP=$(NVCCXCOMP)"
