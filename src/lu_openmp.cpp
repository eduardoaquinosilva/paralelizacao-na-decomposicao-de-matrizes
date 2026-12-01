#include "benchmark_utils.hpp"
#include "linear_algebra.hpp"

#include <iostream>
#include <omp.h>
#include <chrono>


void factorizeLU(Matrix& lu) {
    int n = lu.size();

    for (int l = 0; l < n; l++) {
        double sum = 0;

        double* rowL = lu.rowPtr(l);
        #pragma omp parallel for reduction(+:sum)
        for (int k = 0; k < l; k++) {
            sum += rowL[k] * lu(k,l);
        }

        rowL[l] -= sum;
        sum = 0;


        #pragma omp parallel for
        for (int i = l+1; i < n; i++) {
            double* rowI = lu.rowPtr(i);

            double sum1 = 0;
            double sum2 = 0;

            for (int k = 0; k < l; k++) {
                sum1 += rowI[k] * lu(k,l);
                sum2 += rowL[k] * lu(k,i);
            }

            rowI[l] -= sum1;
            rowI[l] /= rowL[l];
            lu(l,i) -= sum2;

        }
    }
}

Vector forwardSubstitution(const Matrix& lu, const Vector& b) {
    int n = lu.size();
    Vector y(n, 0.0);

    for (int i = 0; i < n; i++) {
        double sum = 0;
        #pragma omp parallel for reduction(+:sum)
        for (int j = 0; j < i; j++) {
            sum += lu(i,j) * y[j];
        }

        y[i] = b[i] - sum;
    }

    return y;
}


Vector backwardSubstitution(const Matrix& lu, const Vector& y) {
    int n = lu.size();
    Vector x(n, 0.0);

    for (int i = n-1; i >= 0; i--) {
        double sum = 0;
        #pragma omp parallel for reduction(+:sum)
        for (int j = i+1; j < n; j++) {
            sum += lu(i,j) * x[j];
        }

        x[i] = (y[i] - sum) / lu(i,i);
    }

    return x;
}

SolveResult solveLinearSystemLU(const Matrix& a, const Vector& b) {
    if (a.size() != static_cast<int>(b.size())) {
        throw std::invalid_argument("Dimensoes de A e b sao incompativeis.");
    }

    Matrix lu = a;

    auto t0 = std::chrono::steady_clock::now();
    factorizeLU(lu);
    auto t1 = std::chrono::steady_clock::now();

    Vector y = forwardSubstitution(lu, b);
    Vector x = backwardSubstitution(lu, y);
    auto t2 = std::chrono::steady_clock::now();

    double factSec = std::chrono::duration<double>(t1 - t0).count();
    double subSec = std::chrono::duration<double>(t2 - t1).count();

    return SolveResult{std::move(x), factSec, subSec};
}

int main(int argc, char* argv[]) {
    try {
        CliOptions options = parseCliOptions(argc, argv);

        if (options.mode == ExecutionMode::Help) {
            printUsage(argv[0]);
            return 0;
        }

        if (options.mode == ExecutionMode::Validate) {
            std::vector<LinearSystem> systems = getValidationSystems();
            for (const auto& system : systems) {
                SolveResult result = solveLinearSystemLU(system.a, system.b);
                printReport("Paralelo OpenMP (PA = LU Right-Looking)", system, result, true);
            }
        } else {
            LinearSystem system = generateDeterministicSystem(options.matrixSize, options.seed);
            SolveResult result = solveLinearSystemLU(system.a, system.b);
            printReport("Paralelo OpenMP (PA = LU Right-Looking)", system, result, options.matrixSize <= 10);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Erro durante a execucao: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
