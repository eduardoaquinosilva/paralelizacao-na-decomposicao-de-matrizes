#include "benchmark_utils.hpp"
#include "linear_algebra.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double PIVOT_TOLERANCE = 1e-12;

// Estrutura compativel com o tipo pre-definido MPI_DOUBLE_INT (usado no MPI_MAXLOC)
// O campo 'value' armazena |a(i, k)| e 'globalRow' armazena o indice global da linha candidata
struct PivotCandidate {
    double value;
    int globalRow;
};

struct DistributedSolveResult {
    SolveResult solverResult;
    double distributionTimeSec;
};

// ============================================================================
// Funcoes auxiliares de mapeamento da distribuicao ciclica 1D por linhas
//
// Ideia: a linha global 'g' pertence ao processo (g % size).
// Exemplo com N=7 linhas e size=3 processos:
//   Rank 0 possui linhas globais: 0, 3, 6  (indices locais: 0, 1, 2)
//   Rank 1 possui linhas globais: 1, 4     (indices locais: 0, 1)
//   Rank 2 possui linhas globais: 2, 5     (indices locais: 0, 1)
//
// Isso garante que, conforme a matriz ativa encolhe no laco k, todos os
// processos percam linhas no mesmo ritmo e permanecam balanceados ate o fim.
// ============================================================================

// Retorna o rank do processo dono da linha global 'globalRow'
inline int ownerOf(int globalRow, int size) {
    return globalRow % size;
}

// Converte indice global para o indice local dentro do buffer do processo dono
inline int localRowOf(int globalRow, int size) {
    return globalRow / size;
}

// Converte indice local (dentro de um processo) de volta para o indice global na matriz N x N
inline int globalRowOf(int localRow, int rank, int size) {
    return localRow * size + rank;
}

// Calcula quantas linhas globais pertencem a um processo especifico (suporta N % size != 0)
inline int countLocalRows(int n, int rank, int size) {
    return (n / size) + (rank < (n % size) ? 1 : 0);
}

// Retorna o menor indice local 'l' cuja linha global satisfaz: globalRowOf(l) >= minGlobalRow.
// Se o processo nao possuir nenhuma linha a partir de minGlobalRow, retorna um valor >= localRows.
// Isso evita percorrer linhas ja finalizadas para descobrir onde comecar os lacos.
inline int firstLocalRowAtOrAfter(int minGlobalRow, int rank, int size) {
    if (minGlobalRow <= rank) {
        return 0;
    }
    // Equivalente a ceil((minGlobalRow - rank) / size) usando aritmetica inteira
    return (minGlobalRow - rank + size - 1) / size;
}

// ============================================================================
// Distribuicao inicial ciclica de A e b (MPI_Scatterv)
// ============================================================================

// O Rank 0 reorganiza as linhas de A e os elementos de b por processo de destino
// e distribui tudo em duas chamadas coletivas de MPI_Scatterv.
// Nota: Nao usa-se MPI_Scatter simples porque, quando N nao e multiplo de size,
// processos diferentes recebem quantidades diferentes de linhas.
void distributeCyclicSystem(const LinearSystem* rootSystem,
                            int n,
                            int rank,
                            int size,
                            std::vector<double>& localLU,
                            std::vector<double>& localB) {
    int localRows = countLocalRows(n, rank, size);
    localLU.assign(static_cast<size_t>(localRows) * static_cast<size_t>(n), 0.0);
    localB.assign(static_cast<size_t>(localRows), 0.0);

    std::vector<double> packedA;
    std::vector<double> packedB;
    std::vector<int> sendCountsA;
    std::vector<int> displsA;
    std::vector<int> sendCountsB;
    std::vector<int> displsB;

    if (rank == 0) {
        packedA.resize(static_cast<size_t>(n) * static_cast<size_t>(n));
        packedB.resize(static_cast<size_t>(n));

        sendCountsA.resize(size);
        displsA.resize(size);
        sendCountsB.resize(size);
        displsB.resize(size);

        // rowStartOffset[p] marca em qual linha do buffer empacotado comeca o bloco do processo p
        std::vector<int> rowStartOffset(size, 0);
        int accumulatedRows = 0;

        for (int p = 0; p < size; ++p) {
            int pRows = countLocalRows(n, p, size);
            rowStartOffset[p] = accumulatedRows;

            sendCountsB[p] = pRows;
            displsB[p] = accumulatedRows;

            sendCountsA[p] = pRows * n;
            displsA[p] = accumulatedRows * n;

            accumulatedRows += pRows;
        }

        // Empacota cada linha global 'g' na posicao correspondente ao seu processo dono
        for (int g = 0; g < n; ++g) {
            int p = ownerOf(g, size);
            int destRow = rowStartOffset[p] + localRowOf(g, size);

            const double* srcRow = rootSystem->a.rowPtr(g);
            double* dstRow = packedA.data() + static_cast<size_t>(destRow) * static_cast<size_t>(n);
            std::copy(srcRow, srcRow + n, dstRow);

            packedB[destRow] = rootSystem->b[g];
        }
    }

    // Buffers de envio (packedA/packedB) e recepcao (localLU/localB) sao sempre distintos
    MPI_Scatterv(rank == 0 ? packedA.data() : nullptr,
                 rank == 0 ? sendCountsA.data() : nullptr,
                 rank == 0 ? displsA.data() : nullptr,
                 MPI_DOUBLE,
                 localLU.data(),
                 localRows * n,
                 MPI_DOUBLE,
                 0,
                 MPI_COMM_WORLD);

    MPI_Scatterv(rank == 0 ? packedB.data() : nullptr,
                 rank == 0 ? sendCountsB.data() : nullptr,
                 rank == 0 ? displsB.data() : nullptr,
                 MPI_DOUBLE,
                 localB.data(),
                 localRows,
                 MPI_DOUBLE,
                 0,
                 MPI_COMM_WORLD);
}

// ============================================================================
// Fatoracao LU distribuida com pivoteamento parcial (PA = LU)
// ============================================================================

// Realiza a fatoracao Right-Looking in-place sobre as linhas locais de cada processo.
// Ao trocar duas linhas no pivoteamento, tambem trocamos as entradas correspondentes de localB.
// Assim, ao final da fatoracao, localB ja contem exatamente o vetor permutado Pb!
void factorizeLUDistributed(std::vector<double>& localLU,
                            std::vector<double>& localB,
                            int n,
                            int rank,
                            int size) {
    int localRows = countLocalRows(n, rank, size);

    // Buffers pre-alocados fora do laco k para evitar alocacoes repetidas na heap
    // Tamanho n + 1 para empacotar a linha inteira (n doubles) + o elemento de localB (1 double)
    std::vector<double> sendSwapBuf(static_cast<size_t>(n) + 1, 0.0);
    std::vector<double> recvSwapBuf(static_cast<size_t>(n) + 1, 0.0);
    std::vector<double> pivotSlice(static_cast<size_t>(n), 0.0);

    for (int k = 0; k < n; ++k) {
        // --------------------------------------------------------------------
        // Busca global do pivo na coluna k (linhas globais i >= k)
        // --------------------------------------------------------------------
        // Processos sem linhas ativas (ex: quando N < size) entram com -1.0 para nunca vencerem
        PivotCandidate localBest{-1.0, n};
        int startPivotSearch = firstLocalRowAtOrAfter(k, rank, size);

        for (int l = startPivotSearch; l < localRows; ++l) {
            double candidate = std::abs(localLU[static_cast<size_t>(l) * static_cast<size_t>(n) + k]);
            if (candidate > localBest.value) {
                localBest.value = candidate;
                localBest.globalRow = globalRowOf(l, rank, size);
            }
        }

        // MPI_Allreduce com MPI_MAXLOC encontra o maior valor global e entrega o resultado
        // (valor + indice global da linha pivo) simultaneamente para TODOS os processos
        PivotCandidate globalBest{-1.0, n};
        MPI_Allreduce(&localBest, &globalBest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);

        // Como todos os processos recebem o mesmo globalBest, todos detectam singularidade juntos
        if (globalBest.value < PIVOT_TOLERANCE) {
            throw std::runtime_error("Matriz singular ou quase singular detectada no passo k = " +
                                     std::to_string(k) + ".");
        }

        int pivotRow = globalBest.globalRow;
        int ownerK = ownerOf(k, size);
        int ownerP = ownerOf(pivotRow, size);

        // --------------------------------------------------------------------
        // Troca de linhas (pivoteamento parcial) incluindo localB (Pb)
        // --------------------------------------------------------------------
        // Importante: troca-se TODAS as n colunas (0..n-1), e nao apenas k..n-1,
        // para manter os multiplicadores de L ja calculados alinhados com a permutacao P.
        if (pivotRow != k) {
            if (ownerK == ownerP) {
                // Caso otimo: as duas linhas pertencem ao mesmo processo (troca local, 0 rede)
                if (rank == ownerK) {
                    int locK = localRowOf(k, size);
                    int locP = localRowOf(pivotRow, size);
                    double* ptrK = localLU.data() + static_cast<size_t>(locK) * static_cast<size_t>(n);
                    double* ptrP = localLU.data() + static_cast<size_t>(locP) * static_cast<size_t>(n);

                    std::swap_ranges(ptrK, ptrK + n, ptrP);
                    std::swap(localB[locK], localB[locP]);
                }
            } else if (rank == ownerK || rank == ownerP) {
                // Donos distintos: apenas os dois processos envolvidos trocam a linha + elemento de b.
                // Usa-se MPI_Sendrecv para enviar e receber simultaneamente, evitando deadlock.
                int partner = (rank == ownerK) ? ownerP : ownerK;
                int myLocalRow = (rank == ownerK) ? localRowOf(k, size) : localRowOf(pivotRow, size);
                double* myRowPtr = localLU.data() + static_cast<size_t>(myLocalRow) * static_cast<size_t>(n);

                std::copy(myRowPtr, myRowPtr + n, sendSwapBuf.begin());
                sendSwapBuf[n] = localB[myLocalRow];

                MPI_Sendrecv(sendSwapBuf.data(), n + 1, MPI_DOUBLE, partner, 0,
                             recvSwapBuf.data(), n + 1, MPI_DOUBLE, partner, 0,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);

                std::copy(recvSwapBuf.begin(), recvSwapBuf.begin() + n, myRowPtr);
                localB[myLocalRow] = recvSwapBuf[n];
            }
        }

        // --------------------------------------------------------------------
        // Difusao economica da linha pivo (colunas k..n-1)
        // --------------------------------------------------------------------
        // Apenas as colunas de k ate n-1 entram na atualizacao da submatriz ativa.
        // Enviar so essa fatia reduz pela metade o volume total de dados trafegados na rede.
        // No processo dono (ownerK), aponta-se diretamente para a linha na memoria (zero-copy).
        int sliceLen = n - k;
        double* bcastBuf = (rank == ownerK)
                               ? (localLU.data() + static_cast<size_t>(localRowOf(k, size)) * static_cast<size_t>(n) + k)
                               : pivotSlice.data();

        MPI_Bcast(bcastBuf, sliceLen, MPI_DOUBLE, ownerK, MPI_COMM_WORLD);

        // --------------------------------------------------------------------
        // Atualizacao local da submatriz ativa (100% paralela, sem comunicacao)
        // --------------------------------------------------------------------
        double pivotValue = bcastBuf[0]; // Equivale a U(k, k)
        int startUpdate = firstLocalRowAtOrAfter(k + 1, rank, size);

        for (int l = startUpdate; l < localRows; ++l) {
            double* rowI = localLU.data() + static_cast<size_t>(l) * static_cast<size_t>(n);
            double multiplier = rowI[k] / pivotValue;
            rowI[k] = multiplier; // Armazena L(i, k) in-place

            // Acesso sequencial em memoria nos dois ponteiros (otimo para cache e vetorizacao SIMD)
            for (int j = k + 1; j < n; ++j) {
                rowI[j] -= multiplier * bcastBuf[j - k];
            }
        }
    }
}

// ============================================================================
// Substituicoes triangulares distribuidas (estrategia Fan-Out)
// ============================================================================

// Substituicao progressiva distribuida: resolve Ly = Pb (L tem diagonal unitaria implicita).
// Estrategia Fan-Out: assim que o valor y[k] fica pronto no dono da linha k, ele e difundido
// via MPI_Bcast e TODOS os processos abatem L(i, k) * y[k] de suas linhas locais i > k em paralelo.
Vector forwardSubstitutionDistributed(const std::vector<double>& localLU,
                                      const std::vector<double>& localB,
                                      int n,
                                      int rank,
                                      int size) {
    int localRows = countLocalRows(n, rank, size);
    Vector localY = localB; // localB ja contem Pb apos o pivoteamento

    for (int k = 0; k < n; ++k) {
        int ownerK = ownerOf(k, size);
        double yk = 0.0;

        if (rank == ownerK) {
            // Todas as contribuicoes anteriores j < k ja foram subtraidas de localY[locK]
            yk = localY[localRowOf(k, size)];
        }

        MPI_Bcast(&yk, 1, MPI_DOUBLE, ownerK, MPI_COMM_WORLD);

        // Atualiza em paralelo todas as linhas locais com indice global i > k
        int startUpdate = firstLocalRowAtOrAfter(k + 1, rank, size);
        for (int l = startUpdate; l < localRows; ++l) {
            localY[l] -= localLU[static_cast<size_t>(l) * static_cast<size_t>(n) + k] * yk;
        }
    }

    return localY;
}

// Substituicao regressiva distribuida: resolve Ux = y (de k = n-1 ate 0).
// O Rank 0 vai gravando cada x[k] recebido no broadcast diretamente no vetor solucao final,
// dispensando qualquer MPI_Gather ao termino da execucao.
Vector backwardSubstitutionDistributed(const std::vector<double>& localLU,
                                       const Vector& localY,
                                       int n,
                                       int rank,
                                       int size) {
    int localRows = countLocalRows(n, rank, size);
    Vector localX = localY;
    Vector globalX;

    if (rank == 0) {
        globalX.assign(static_cast<size_t>(n), 0.0);
    }

    for (int k = n - 1; k >= 0; --k) {
        int ownerK = ownerOf(k, size);
        double xk = 0.0;

        if (rank == ownerK) {
            int locK = localRowOf(k, size);
            double diag = localLU[static_cast<size_t>(locK) * static_cast<size_t>(n) + k];
            xk = localX[locK] / diag;
        }

        MPI_Bcast(&xk, 1, MPI_DOUBLE, ownerK, MPI_COMM_WORLD);

        if (rank == 0) {
            globalX[k] = xk;
        }

        // Atualiza em paralelo todas as linhas locais com indice global i < k.
        // Como firstLocalRowAtOrAfter(k) retorna o primeiro indice local com global >= k,
        // todos os indices locais em [0, endUpdate - 1] possuem global < k.
        int endUpdate = std::min(localRows, firstLocalRowAtOrAfter(k, rank, size));
        for (int l = 0; l < endUpdate; ++l) {
            localX[l] -= localLU[static_cast<size_t>(l) * static_cast<size_t>(n) + k] * xk;
        }
    }

    return globalX;
}

// ============================================================================
// Orquestracao do solver MPI e cronometragem sincronizada
// ============================================================================

DistributedSolveResult solveLinearSystemMPI(const LinearSystem* rootSystem, int rank, int size) {
    int n = 0;
    if (rank == 0) {
        // Se as dimensoes forem incompativeis, propaga-se -1 via Bcast para todos abortarem sem deadlock
        if (rootSystem->a.size() != static_cast<int>(rootSystem->b.size())) {
            n = -1;
        } else {
            n = rootSystem->a.size();
        }
    }

    // Todos os processos precisam conhecer a dimensao N antes de alocar seus buffers locais
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (n < 0) {
        throw std::invalid_argument("Dimensoes de A e b sao incompativeis.");
    }

    std::vector<double> localLU;
    std::vector<double> localB;

    // Barreiras garantem que o tempo medido por MPI_Wtime reflita o wall-clock real
    // ate o processo mais lento finalizar cada etapa
    MPI_Barrier(MPI_COMM_WORLD);
    double tDist0 = MPI_Wtime();
    distributeCyclicSystem(rootSystem, n, rank, size, localLU, localB);
    MPI_Barrier(MPI_COMM_WORLD);
    double tDist1 = MPI_Wtime();

    double tFact0 = MPI_Wtime();
    factorizeLUDistributed(localLU, localB, n, rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
    double tFact1 = MPI_Wtime();

    double tSub0 = MPI_Wtime();
    Vector localY = forwardSubstitutionDistributed(localLU, localB, n, rank, size);
    Vector globalX = backwardSubstitutionDistributed(localLU, localY, n, rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
    double tSub1 = MPI_Wtime();

    return DistributedSolveResult{
        SolveResult{std::move(globalX), tFact1 - tFact0, tSub1 - tSub0},
        tDist1 - tDist0
    };
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int exitCode = 0;

    try {
        CliOptions options = parseCliOptions(argc, argv);

        if (options.mode == ExecutionMode::Help) {
            if (rank == 0) {
                printUsage(argv[0]);
            }
            MPI_Finalize();
            return 0;
        }

        std::string solverLabel =
            "MPI (PA = LU em Blocos Ciclico 1D, " + std::to_string(size) + " processos)";

        if (options.mode == ExecutionMode::Validate) {
            std::vector<LinearSystem> systems;
            int numSystems = 0;
            std::string initError;

            // Apenas o processo raiz instancia os sistemas de validacao e faz I/O
            if (rank == 0) {
                try {
                    systems = getValidationSystems();
                    numSystems = static_cast<int>(systems.size());
                } catch (const std::exception& ex) {
                    numSystems = -1;
                    initError = ex.what();
                }
            }

            MPI_Bcast(&numSystems, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (numSystems < 0) {
                throw std::runtime_error(rank == 0 ? initError : "Falha na inicializacao no Rank 0.");
            }

            for (int s = 0; s < numSystems; ++s) {
                const LinearSystem* sysPtr = (rank == 0) ? &systems[s] : nullptr;
                DistributedSolveResult distResult = solveLinearSystemMPI(sysPtr, rank, size);

                if (rank == 0) {
                    printReport(solverLabel, systems[s], distResult.solverResult, true);
                    std::cout << std::fixed << std::setprecision(6)
                              << "Tempo de distribuicao inicial: "
                              << distResult.distributionTimeSec << " s\n\n";
                }
            }
        } else {
            LinearSystem system;
            int initOk = 1;
            std::string initError;

            if (rank == 0) {
                try {
                    system = generateDeterministicSystem(options.matrixSize, options.seed);
                } catch (const std::exception& ex) {
                    initOk = 0;
                    initError = ex.what();
                }
            }

            // Garante que todos os processos saibam se o Rank 0 conseguiu alocar e gerar o sistema
            MPI_Bcast(&initOk, 1, MPI_INT, 0, MPI_COMM_WORLD);
            if (!initOk) {
                throw std::runtime_error(rank == 0 ? initError : "Falha ao gerar sistema no Rank 0.");
            }

            const LinearSystem* sysPtr = (rank == 0) ? &system : nullptr;
            DistributedSolveResult distResult = solveLinearSystemMPI(sysPtr, rank, size);

            if (rank == 0) {
                printReport(solverLabel, system, distResult.solverResult, options.matrixSize <= 10);
                std::cout << std::fixed << std::setprecision(6)
                          << "Tempo de distribuicao inicial (Scatterv): "
                          << distResult.distributionTimeSec << " s\n";
            }
        }
    } catch (const std::exception& ex) {
        if (rank == 0) {
            std::cerr << "Erro durante a execucao MPI: " << ex.what() << "\n";
        }
        exitCode = 1;
    }

    MPI_Finalize();
    return exitCode;
}
