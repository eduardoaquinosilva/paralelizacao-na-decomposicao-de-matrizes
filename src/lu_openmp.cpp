#include "benchmark_utils.hpp"
#include "linear_algebra.hpp"

#include <iostream>
#include <omp.h>
#include <chrono>

// Realizar a fatoração LU in-place
// Durante a execução as linhas e colunas da diagonal para cima são trocados para permitir percorrer as colunas de U com mais eficiencia
// Mesmo que para realizar a trocar e depois desfazer tenha operações extra antes e depois devido eficiencia de acessar as colunas de forma sequencial o custo é compensado
void factorizeLU(Matrix& lu) {
    int n = lu.size();

    // Realizar a trocar para otimização
    // Troca as linhas e colunas na parte superior (U) do LU
    // Tem como objetivo permitir percorrer as colunas de forma sequencial na memoria
    // Depois da trocar para acessar qualquer index i,j locarizado da diagonal para cima ficar da seguinte forma (n-1-j,n-1-i)
    #pragma omp parallel for
    for (int i=0; i < n/2; i++) {
        double *rowI = lu.rowPtr(i);
        #pragma omp parallel for
        for (int j = i; j < n-1-i; j++) {
            double tmp = rowI[j];
            rowI[j] = lu(n-1-j, n-1-i);
            lu(n-1-j, n-1-i) = tmp;
        }
    }

    for (int l = 0; l < n; l++) {
        double sum = 0;

        double* rowL = lu.rowPtr(l);
        double* colL = lu.rowPtr(n-1-l); // coluna l

        #pragma omp parallel for reduction(+:sum)
        for (int k = 0; k < l; k++) {
            sum += rowL[k] * colL[n-1-k]; // colL[n-1-k] seria equivalente a lu(k,l) sem a trocar
        }

        // Calcular o valor de U na diagonal (l,l)
        lu(n-1-l,n-1-l) -= sum; // lu(n-1-l,n-1-l) seria equivalente a lu(l,l) sem a trocar

        // Calcular de forma paralela todos abaixo e na frente da diagonal atual
        #pragma omp parallel for
        for (int i = l+1; i < n; i++) {
            double* rowI = lu.rowPtr(i);
            double* colI = lu.rowPtr(n-1-i); // coluna i

            double sum1 = 0;
            double sum2 = 0;

            // Esse for não foi paralelizado devido ele está dentro de for que já está paralelizado.
            // Nos testes não foi notado diferenças em paralelizar esse
            for (int k = 0; k < l; k++) {
                sum1 += rowI[k] * colL[n-1-k]; // colL[n-1-k] seria equivalente a lu(k,l) sem a trocar
                sum2 += rowL[k] * colI[n-1-k]; // colI[n-1-k] seria equivalente a lu(k,i) sem a trocar
            }

            rowI[l] -= sum1;
            rowI[l] /= lu(n-1-l,n-1-l); // lu(n-1-l,n-1-l) seria equivalente a lu(l,l) sem a trocar
            colI[n-1-l] -= sum2; // colI[n-1-l] seria equivalente a lu(l,i) sem a trocar
        }
    }

    // Desfazar a trocar antes de retornar (mesmo codigo que tem no inicio da função)
    #pragma omp parallel for
    for (int i=0; i < n/2; i++) {
        double *rowI = lu.rowPtr(i);
        #pragma omp parallel for
        for (int j = i; j < n-1-i; j++) {
            double tmp = rowI[j];
            rowI[j] = lu(n-1-j, n-1-i);
            lu(n-1-j, n-1-i) = tmp;
        }
    }
}

// Resolver Ly = b
Vector forwardSubstitution(const Matrix& lu, const Vector& b) {
    int n = lu.size();
    Vector y(n, 0.0);

    for (int i = 0; i < n; i++) {
        double sum = 0;

        const double* rowI = lu.rowPtr(i);

        #pragma omp parallel for reduction(+:sum)
        for (int j = 0; j < i; j++) {
            sum += rowI[j] * y[j];
        }

        y[i] = b[i] - sum;
    }

    return y;
}

// Resolver Ux = y
Vector backwardSubstitution(const Matrix& lu, const Vector& y) {
    int n = lu.size();
    Vector x(n, 0.0);

    for (int i = n-1; i >= 0; i--) {
        double sum = 0;

        const double* rowI = lu.rowPtr(i);

        #pragma omp parallel for reduction(+:sum)
        for (int j = i+1; j < n; j++) {
            sum += rowI[j] * x[j];
        }

        x[i] = (y[i] - sum) / rowI[i];
    }

    return x;
}

// Resolver Ax = b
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
