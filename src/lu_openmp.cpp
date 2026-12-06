#include "benchmark_utils.hpp"
#include "linear_algebra.hpp"

#include <algorithm>
#include <iostream>
#include <omp.h>
#include <chrono>
#include <vector>

// Realizar a trocar para otimização
// Troca as linhas e colunas na parte superior (U) do LU
// Tem como objetivo permitir percorrer as colunas de forma sequencial na memoria
// Depois da trocar para acessar qualquer index i,j locarizado da diagonal para cima ficar da seguinte forma (n-1-j,n-1-i)
inline void swapRowColU(Matrix &lu) {
    int n = lu.size();

    #pragma omp parallel for
    for (int i=0; i < n/2; i++) {
        double *rowI = lu.rowPtr(i);
        #pragma omp parallel for
        for (int j = i; j < n-1-i; j++) {
             std::swap(rowI[j], lu(n-1-j, n-1-i));
        }
    }
}

// Realizar a fatoração LU in-place
// Durante a execução as linhas e colunas da diagonal para cima são trocados para permitir percorrer as colunas de U com mais eficiencia
// Mesmo que para realizar a trocar e depois desfazer tenha operações extra antes e depois devido eficiencia de acessar as colunas de forma sequencial o custo é compensado
void factorizeLU(Matrix& lu, std::vector<int>& perm) {
    int n = lu.size();

    perm.resize(n);
    std::iota(perm.begin(), perm.end(), 0);

    // Faz a troca para otimização
    swapRowColU(lu);

    std::vector<double> candidates(n);

    for (int l = 0; l < n; l++) {
        int pivotRow = n-1; // Maior valor possivel
        double maxValue = 0; // Menor valor possivel

        // Encontrar o maior maxValue possivel
        #pragma omp parallel for reduction(max:maxValue)
        for (int i = l; i < n; ++i) {
            double sum = 0;

            double* rowI = lu.rowPtr(i);
            double* colL = lu.rowPtr(n-1-l);

            #pragma omp parallel for reduction(+:sum)
            for (int k = 0; k < l; k++) {
                sum += rowI[k] * colL[n-1-k];
            }

            double value = (i == l) ? lu(n-1-l, n-1-i) : lu(i,l); // lu(n-1-l, n-1-i) é equivalente a lu(i,l), isso acontece devido a trocar

            double candidate = std::abs(value - sum);

            candidates[i] = candidate;

            maxValue = std::max(maxValue, candidate);
        }

        // Encontrar o menor pivotRow que o value encontrado no loop anterior seja igual ao maximo
        #pragma omp parallel for reduction(min:pivotRow)
        for (int i = l; i < n; ++i) {
            if (candidates[i] == maxValue) {
                pivotRow = std::min(pivotRow, i);
            }
        }

        // Troca as linhas se necessario
        if (pivotRow != l) {
            double* rowL = lu.rowPtr(l);
            double *rowPivot = lu.rowPtr(pivotRow);

            // Pecorrer todas as colunas
            // Os if é devido que se estive na parte do U que teve as linhas e colunas trocadas o calculo do index é diferente
            #pragma omp parallel for
            for (int j =  0; j < n; ++j) {

                // Ambos os elementos estão na parte L da matriz (j < l <= pivotRow)
                if (j < l) {
                    std::swap(rowL[j], rowPivot[j]);
                }
                // O primeiro está na parte U da matriz (foi trocado) e a outra na parte L (l <= j < pivotRow)
                else if (j < pivotRow) {
                    std::swap(
                        lu(n - 1 - j,n - 1 - l), // lu(n - 1 - j,n - 1 - l) seria equivalente a lu(l,j)
                        rowPivot[j]
                    );
                }
                // Ambos estão na parte U (l <= pivotRow <= j)
                else {
                    std::swap(
                        lu(n - 1 - j,n - 1 - l), // lu(n - 1 - j,n - 1 - l) seria equivalente a lu(l,j)
                        lu(n - 1 - j,n - 1 - pivotRow) // lu(n - 1 - j,n - 1 - pivotRow) seria equivalente a lu(pivotRow,j)
                    );
                }
            }

            // Só deve acontece uma vez
            #pragma omp single
            std::swap(perm[l], perm[pivotRow]);
        }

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

    // Desfazar a trocar antes de retornar
    swapRowColU(lu);
}

// Resolver Ly = b
Vector forwardSubstitution(const Matrix& lu, const Vector& b,const std::vector<int>& perm) {
    int n = lu.size();
    Vector y(n, 0.0);

    for (int i = 0; i < n; i++) {
        double sum = 0;

        const double* rowI = lu.rowPtr(i);

        #pragma omp parallel for reduction(+:sum)
        for (int j = 0; j < i; j++) {
            sum += rowI[j] * y[j];
        }

        y[i] = b[perm[i]] - sum;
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
