

CXX      = g++
NVCC     = nvcc
SM      ?= sm_120

CXXFLAGS = -O3 -std=c++14
OMPFLAGS = -fopenmp
CUFLAGS  = -O3 -arch=$(SM) -std=c++14 -Xcompiler -O3

SRCDIR   = src

SEQ_SRC  = $(SRCDIR)/kmeans_sequential.cpp
OMP_SRC  = $(SRCDIR)/kmeans_openmp.cpp
CU_SRC   = $(SRCDIR)/kmeans_cuda.cu

.PHONY: all seq omp cuda clean

all: seq omp cuda

seq: kmeans_seq
kmeans_seq: $(SEQ_SRC)
	$(CXX) $(CXXFLAGS) -o $@ $< -lm
	@echo "Built: kmeans_seq"

omp: kmeans_omp
kmeans_omp: $(OMP_SRC)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ $< -lm
	@echo "Built: kmeans_omp"

cuda: kmeans_cuda
kmeans_cuda: $(CU_SRC)
	$(NVCC) $(CUFLAGS) -o $@ $<
	@echo "Built: kmeans_cuda"

clean:
	rm -f kmeans_seq kmeans_omp kmeans_cuda
	rm -f kmeans_seq.exe kmeans_omp.exe kmeans_cuda.exe
