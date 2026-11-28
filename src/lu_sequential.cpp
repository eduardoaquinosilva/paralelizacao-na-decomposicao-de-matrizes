#include "benchmark_utils.hpp"
#include "linear_algebra.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

constexpr double PIVOT_TOLERANCE = 1e-12;

// Realiza a fatoracao LU in-place com pivoteamento parcial (PA = LU)
// Os multiplicadores de L (abaixo da diagonal) e U (diagonal e acima) ficam armazenados em 'lu'
void factorizeLU(Matrix& lu, std::vector<int>& perm) {
    int n = lu.size();
    perm.resize(n);
    std::iota(perm.begin(), perm.end(), 0);

    for (int k = 0; k < n; ++k) {
        // Pivoteamento parcial: busca o maior elemento em modulo na coluna k (linhas k..n-1)
        int pivotRow = k;
        double maxVal = std::abs(lu(k, k));

        for (int i = k + 1; i < n; ++i) {
            double candidate = std::abs(lu(i, k));
            if (candidate > maxVal) {
                maxVal = candidate;
                pivotRow = i;
            }
        }

        // Verifica se a matriz e singular ou numericamente instavel
        if (maxVal < PIVOT_TOLERANCE) {
            throw std::runtime_error("Matriz singular ou quase singular detectada no passo k = " +
                                     std::to_string(k) + ".");
        }

        // Troca de linhas na matriz combinada LU e atualizacao do vetor de permutacao P
        if (pivotRow != k) {
            lu.swapRows(k, pivotRow);
            std::swap(perm[k], perm[pivotRow]);
        }

        // Calculo dos multiplicadores (coluna k) e atualizacao da submatriz ativa (Right-Looking)
        double pivotValue = lu(k, k);
        const double* rowK = lu.rowPtr(k);

        for (int i = k + 1; i < n; ++i) {
            double* rowI = lu.rowPtr(i);
            double multiplier = rowI[k] / pivotValue;
            rowI[k] = multiplier; // Armazena L(i, k) in-place

            for (int j = k + 1; j < n; ++j) {
                rowI[j] -= multiplier * rowK[j];
            }
        }
    }
}

// Substituicao progressiva: resolve Ly = Pb (L possui diagonal unitaria implicita)
Vector forwardSubstitution(const Matrix& lu, const Vector& b, const std::vector<int>& perm) {
    int n = lu.size();
    Vector y(n, 0.0);

    for (int i = 0; i < n; ++i) {
        const double* rowI = lu.rowPtr(i);
        double sum = 0.0;

        for (int j = 0; j < i; ++j) {
            sum += rowI[j] * y[j];
        }

        y[i] = b[perm[i]] - sum;
    }

    return y;
}

// Substituicao regressiva: resolve Ux = y
Vector backwardSubstitution(const Matrix& lu, const Vector& y) {
    int n = lu.size();
    Vector x(n, 0.0);

    for (int i = n - 1; i >= 0; --i) {
        const double* rowI = lu.rowPtr(i);
        double sum = 0.0;

        for (int j = i + 1; j < n; ++j) {
            sum += rowI[j] * x[j];
        }

        x[i] = (y[i] - sum) / rowI[i];
    }

    return x;
}

// Resolve Ax = b preservando a matriz original A para o calculo posterior do residuo
SolveResult solveLinearSystemLU(const Matrix& a, const Vector& b) {
    if (a.size() != static_cast<int>(b.size())) {
        throw std::invalid_argument("Dimensoes de A e b sao incompativeis.");
    }

    Matrix lu = a;
    std::vector<int> perm;

    auto t0 = std::chrono::steady_clock::now();
    factorizeLU(lu, perm);
    auto t1 = std::chrono::steady_clock::now();

    Vector y = forwardSubstitution(lu, b, perm);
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
                printReport("Sequencial (PA = LU Right-Looking)", system, result, true);
            }
        } else {
            LinearSystem system = generateDeterministicSystem(options.matrixSize, options.seed);
            SolveResult result = solveLinearSystemLU(system.a, system.b);
            printReport("Sequencial (PA = LU Right-Looking)", system, result, options.matrixSize <= 10);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Erro durante a execucao: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
