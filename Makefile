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

TARGET    := align-gpu
BUILD     := build

OBJS := $(BUILD)/genome_index.o $(BUILD)/fastq_sam_io.o $(BUILD)/align_gpu_engine.o $(BUILD)/main.o

.PHONY: all clean

all: $(TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/genome_index.o: src/genome_index.cpp src/genome_index.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/fastq_sam_io.o: src/fastq_sam_io.cpp src/fastq_sam_io.hpp src/genome_index.hpp src/common.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/align_gpu_engine.o: src/align_gpu_engine.cu src/align_gpu_engine.cuh src/genome_index.hpp src/fastq_sam_io.hpp src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD)/main.o: src/main.cu src/genome_index.hpp src/fastq_sam_io.hpp src/align_gpu_engine.cuh src/common.hpp | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -arch=sm_$(SM) $(OBJS) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD) $(TARGET)
