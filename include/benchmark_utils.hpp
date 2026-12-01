#ifndef BENCHMARK_UTILS_HPP
#define BENCHMARK_UTILS_HPP

#include "linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

struct LinearSystem {
    std::string name;
    Matrix a;
    Vector b;
    Vector expectedX; // Vazio quando a solucao analitica nao for pre-definida
};

struct ResidualMetrics {
    double absoluteResidual;
    double relativeResidual;
};

struct SolveResult {
    Vector x;
    double factorizationTimeSec;
    double substitutionTimeSec;
    double totalTimeSec() const { return factorizationTimeSec + substitutionTimeSec; }
};

enum class ExecutionMode {
    Validate,
    Benchmark,
    Help
};

struct CliOptions {
    ExecutionMode mode = ExecutionMode::Validate;
    int matrixSize = 1000;
    uint64_t seed = 42;
};

// Gera um sistema linear deterministico n x n a partir de uma semente fixa
inline LinearSystem generateDeterministicSystem(int n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);

    Matrix a(n);
    Vector b(n, 0.0);

    for (int i = 0; i < n; ++i) {
        double* row = a.rowPtr(i);
        for (int j = 0; j < n; ++j) {
            row[j] = dist(rng);
        }
        b[i] = dist(rng);
    }

    return LinearSystem{
        "Sistema Aleatorio Deterministico (" + std::to_string(n) + "x" + std::to_string(n) +
            ", seed=" + std::to_string(seed) + ")",
        std::move(a),
        std::move(b),
        {}
    };
}

// Retorna casos pequenos para validar corretude matematica e pivoteamento parcial
inline std::vector<LinearSystem> getValidationSystems() {
    std::vector<LinearSystem> systems;

    // Caso 1: Sistema 3x3 de referencia
    systems.push_back(LinearSystem{
        "Caso 1: Sistema 3x3 (referencia inicial)",
        Matrix(3, {
            1.0, 1.0,  2.0,
            2.0, 4.0, -3.0,
            3.0, 6.0, -5.0
        }),
        {9.0, 1.0, 0.0},
        {1.0, 2.0, 3.0}
    });

    // Caso 2: Sistema 3x3 com pivo inicial nulo (exige pivoteamento parcial PA = LU)
    systems.push_back(LinearSystem{
        "Caso 2: Sistema 3x3 com a[0][0] = 0 (teste de pivoteamento)",
        Matrix(3, {
             0.0,  2.0,  1.0,
             1.0, -2.0, -3.0,
            -1.0,  1.0,  2.0
        }),
        {5.0, -6.0, 3.0},
        {1.0, 2.0, 1.0}
    });

    // Caso 3: Sistema 10x10 de referencia
    systems.push_back(LinearSystem{
        "Caso 3: Sistema 10x10 (referencia diagonalmente dominante)",
        Matrix(10, {
            10.0, -1.0,  2.0,  0.0,  1.0, -1.0,  0.0,  2.0, -1.0,  1.0,
            -1.0, 11.0, -1.0,  3.0,  0.0,  2.0, -1.0,  0.0,  1.0, -2.0,
             2.0, -1.0, 12.0, -1.0,  2.0,  0.0,  1.0, -1.0,  0.0,  1.0,
             0.0,  3.0, -1.0, 13.0, -1.0,  1.0,  0.0,  2.0, -1.0,  0.0,
             1.0,  0.0,  2.0, -1.0, 11.0, -2.0,  1.0,  0.0,  1.0, -1.0,
            -1.0,  2.0,  0.0,  1.0, -2.0, 14.0, -1.0,  1.0,  0.0,  2.0,
             0.0, -1.0,  1.0,  0.0,  1.0, -1.0, 10.0, -2.0,  1.0,  0.0,
             2.0,  0.0, -1.0,  2.0,  0.0,  1.0, -2.0, 12.0, -1.0,  1.0,
            -1.0,  1.0,  0.0, -1.0,  1.0,  0.0,  1.0, -1.0, 11.0, -2.0,
             1.0, -2.0,  1.0,  0.0, -1.0,  2.0,  0.0,  1.0, -2.0, 13.0
        }),
        {25.0, 33.0, 44.0, 66.0, 48.0, 93.0, 48.0, 78.0, 67.0, 99.0},
        {}
    });

    // Caso 4: Sistema 10x10
    systems.push_back(LinearSystem{
        "Caso 4: sistema 10x10",
        Matrix(10, {
            2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            2.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
            -2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            2.0, -1.0, 2.0, 3.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0,
            -2.0, 1.0, -2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            2.0, -1.0, 2.0, -1.0, 2.0, 3.0, 2.0, 2.0, 2.0, 2.0,
            -2.0, 1.0, -2.0, 1.0, -2.0, 1.0, 2.0, 1.0, 1.0, 1.0,
            2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0, 3.0, 2.0, 2.0,
            -2.0, 1.0, -2.0, 1.0, -2.0, 1.0, -2.0, 1.0, 2.0, 1.0,
            2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0, -1.0, 2.0, 3.0
        }),
        {56, 112, 55, 108, 48, 98, 35, 82, 16, 60},
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
    });

    return systems;
}

// Calcula a norma infinito do residuo ||Ax - b||_inf e o residuo relativo
inline ResidualMetrics computeResidual(const Matrix& a, const Vector& x, const Vector& b) {
    int n = a.size();
    double maxResidual = 0.0;
    double normA = 0.0;
    double normX = 0.0;
    double normB = 0.0;

    for (int i = 0; i < n; ++i) {
        const double* row = a.rowPtr(i);
        double ax = 0.0;
        double rowSum = 0.0;

        for (int j = 0; j < n; ++j) {
            ax += row[j] * x[j];
            rowSum += std::abs(row[j]);
        }

        maxResidual = std::max(maxResidual, std::abs(ax - b[i]));
        normA = std::max(normA, rowSum);
        normX = std::max(normX, std::abs(x[i]));
        normB = std::max(normB, std::abs(b[i]));
    }

    double denominator = normA * normX + normB;
    double relResidual = (denominator > 0.0) ? (maxResidual / denominator) : maxResidual;

    return ResidualMetrics{maxResidual, relResidual};
}

// Calcula o maior erro absoluto em relacao a uma solucao exata conhecida
inline double computeMaxError(const Vector& computed, const Vector& expected) {
    double maxErr = 0.0;
    for (size_t i = 0; i < computed.size(); ++i) {
        maxErr = std::max(maxErr, std::abs(computed[i] - expected[i]));
    }
    return maxErr;
}

inline void printUsage(const std::string& programName) {
    std::cout << "Uso:\n"
              << "  " << programName << " --validate\n"
              << "  " << programName << " --benchmark <N> [seed]\n"
              << "  " << programName << " --help\n\n"
              << "Opcoes:\n"
              << "  --validate             Executa a suite de casos pequenos de validacao.\n"
              << "  --benchmark <N> [seed] Gera uma matriz N x N deterministica (seed padrao: 42).\n"
              << "  --help                 Exibe esta mensagem de ajuda.\n";
}

inline CliOptions parseCliOptions(int argc, char* argv[]) {
    CliOptions options;

    if (argc <= 1) {
        return options; // Modo padrao: validacao
    }

    std::string flag = argv[1];
    if (flag == "--validate") {
        options.mode = ExecutionMode::Validate;
    } else if (flag == "--benchmark") {
        options.mode = ExecutionMode::Benchmark;
        if (argc < 3) {
            throw std::invalid_argument("Informe o tamanho N da matriz apos --benchmark.");
        }
        options.matrixSize = std::stoi(argv[2]);
        if (options.matrixSize <= 0) {
            throw std::invalid_argument("O tamanho N da matriz deve ser maior que zero.");
        }
        if (argc >= 4) {
            options.seed = std::stoull(argv[3]);
        }
    } else if (flag == "--help" || flag == "-h") {
        options.mode = ExecutionMode::Help;
    } else {
        throw std::invalid_argument("Argumento desconhecido: " + flag);
    }

    return options;
}

inline void printReport(const std::string& solverLabel,
                        const LinearSystem& system,
                        const SolveResult& result,
                        bool showVector) {
    ResidualMetrics metrics = computeResidual(system.a, result.x, system.b);
    bool passed = metrics.relativeResidual < 1e-11;

    std::cout << "============================================================\n";
    std::cout << "Solver: " << solverLabel << "\n";
    std::cout << "Sistema: " << system.name << "\n";
    std::cout << "------------------------------------------------------------\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Tempo de fatoracao LU:   " << result.factorizationTimeSec << " s\n";
    std::cout << "Tempo de substituicoes:  " << result.substitutionTimeSec << " s\n";
    std::cout << "Tempo total do solver:   " << result.totalTimeSec() << " s\n";
    std::cout << std::scientific << std::setprecision(3);
    std::cout << "Residuo absoluto ||Ax-b||: " << metrics.absoluteResidual << "\n";
    std::cout << "Residuo relativo:          " << metrics.relativeResidual << "\n";

    if (!system.expectedX.empty()) {
        double maxErr = computeMaxError(result.x, system.expectedX);
        std::cout << "Erro maximo ||x - x*||:    " << maxErr << "\n";
        passed = passed && (maxErr < 1e-10);
    }

    std::cout << "Status da validacao:     " << (passed ? "APROVADO" : "REPROVADO") << "\n";

    if (showVector) {
        std::cout << "Solucao x: ";
        printVector(result.x, 10);
        std::cout << "\n";
    }
    std::cout << "============================================================\n";
}

#endif // BENCHMARK_UTILS_HPP
