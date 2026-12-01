CXX      := g++
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -Iinclude

BIN_DIR  := bin
SEQ_BIN  := $(BIN_DIR)/lu_sequential
OMP_BIN := $(BIN_DIR)/lu_openmp

N        ?= 1000
SEED     ?= 42

.PHONY: all seq validate-seq bench-seq omp validate-omp bench-omp clean

all: seq omp

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

seq: $(SEQ_BIN)

$(SEQ_BIN): src/lu_sequential.cpp include/linear_algebra.hpp include/benchmark_utils.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) src/lu_sequential.cpp -o $(SEQ_BIN)

validate-seq: seq
	./$(SEQ_BIN) --validate

bench-seq: seq
	./$(SEQ_BIN) --benchmark $(N) $(SEED)

omp: $(OMP_BIN)

$(OMP_BIN): src/lu_openmp.cpp include/linear_algebra.hpp include/benchmark_utils.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) -fopenmp src/lu_openmp.cpp -o $(OMP_BIN)

validate-omp: omp
	./$(OMP_BIN) --validate

bench-omp: omp
	./$(OMP_BIN) --benchmark $(N) $(SEED)

clean:
	rm -rf $(BIN_DIR)
