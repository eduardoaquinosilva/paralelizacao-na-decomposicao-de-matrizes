CXX       := g++
MPICXX    := mpic++
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Iinclude
OMPFLAGS  := -fopenmp

BIN_DIR   := bin
SEQ_BIN   := $(BIN_DIR)/lu_sequential
OMP_BIN   := $(BIN_DIR)/lu_openmp
MPI_BIN   := $(BIN_DIR)/lu_mpi

N         ?= 1000
SEED      ?= 42
THREADS   ?= 4
NP        ?= 4
MPI_FLAGS ?=

.PHONY: all seq validate-seq validate-omp validate-mpi bench-seq omp bench-omp bench-mpi clean

all: seq omp mpi

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

seq: $(SEQ_BIN)

$(SEQ_BIN): src/lu_sequential.cpp include/linear_algebra.hpp include/benchmark_utils.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) src/lu_sequential.cpp -o $(SEQ_BIN)

omp: $(OMP_BIN)

$(OMP_BIN): src/lu_openmp.cpp include/linear_algebra.hpp include/benchmark_utils.hpp | $(BIN_DIR)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) src/lu_openmp.cpp -o $(OMP_BIN)

mpi: $(MPI_BIN)

$(MPI_BIN): src/lu_mpi.cpp include/linear_algebra.hpp include/benchmark_utils.hpp | $(BIN_DIR)
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX src/lu_mpi.cpp -o $(MPI_BIN)

validate-seq: seq
	./$(SEQ_BIN) --validate

validate-omp: omp
	OMP_NUM_THREADS=$(THREADS) ./$(OMP_BIN) --validate

validate-mpi: mpi
	mpirun $(MPI_FLAGS) -np $(NP) ./$(MPI_BIN) --validate

bench-seq: seq
	./$(SEQ_BIN) --benchmark $(N) $(SEED)

bench-omp: omp
	OMP_NUM_THREADS=$(THREADS) ./$(OMP_BIN) --benchmark $(N) $(SEED)

bench-mpi: mpi
	mpirun $(MPI_FLAGS) -np $(NP) ./$(MPI_BIN) --benchmark $(N) $(SEED)

clean:
	rm -rf $(BIN_DIR)
