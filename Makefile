CUDA_HOME ?= /usr/local/cuda-11.8
NVCC      := $(CUDA_HOME)/bin/nvcc
CXX       := g++

SM ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | tr -d ' ')
ifeq ($(SM),)
  SM := 75
endif

CXXFLAGS  := -O3 -std=c++17 -march=native -pthread -Wall -Wextra -Wno-unused-parameter
NVCCFLAGS := -O3 -std=c++17 -arch=sm_$(SM) --use_fast_math -Xcompiler "-O3 -pthread -Wall -Wno-unused-parameter"
LDFLAGS   := -L$(CUDA_HOME)/lib64 -lz -lpthread

# Optional bgzf-gpu integration (auto-detected if ../bgzf-gpu exists; override with USE_BGZF_GPU=0 or BGZF_GPU_DIR=...)
BGZF_GPU_DIR ?= ../bgzf-gpu
USE_BGZF_GPU ?= $(if $(wildcard $(BGZF_GPU_DIR)/src/deflate_gpu.cu),1,0)

TARGET    := align-gpu
BUILD     := build

OBJS := $(BUILD)/genome_index.o $(BUILD)/fastq_sam_io.o $(BUILD)/align_gpu_engine.o $(BUILD)/main.o

ifeq ($(USE_BGZF_GPU),1)
  BGZF_FLAGS := -DALIGN_GPU_HAS_BGZF_GPU=1 -I$(BGZF_GPU_DIR)/src
  OBJS += $(BUILD)/bgzf_io.o $(BUILD)/deflate_gpu.o
else
  BGZF_FLAGS :=
endif

.PHONY: all clean

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/genome_index.o: src/genome_index.cpp src/genome_index.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/fastq_sam_io.o: src/fastq_sam_io.cpp src/fastq_sam_io.hpp src/genome_index.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(BGZF_FLAGS) -c $< -o $@

$(BUILD)/align_gpu_engine.o: src/align_gpu_engine.cu src/align_gpu_engine.cuh src/genome_index.hpp src/fastq_sam_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(BGZF_FLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.cu src/genome_index.hpp src/fastq_sam_io.hpp src/align_gpu_engine.cuh src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(BGZF_FLAGS) -c $< -o $@

ifeq ($(USE_BGZF_GPU),1)
$(BUILD)/bgzf_io.o: $(BGZF_GPU_DIR)/src/bgzf_io.cpp $(BGZF_GPU_DIR)/src/bgzf_io.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -I$(BGZF_GPU_DIR)/src -c $< -o $@

$(BUILD)/deflate_gpu.o: $(BGZF_GPU_DIR)/src/deflate_gpu.cu $(BGZF_GPU_DIR)/src/deflate_gpu.cuh $(BGZF_GPU_DIR)/src/bgzf_io.hpp | $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler "-O3 -pthread -Wall -Wno-unused-parameter" -I$(BGZF_GPU_DIR)/src -c $< -o $@
endif

$(TARGET): $(OBJS)
	$(NVCC) -arch=sm_$(SM) $(OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(TARGET)
