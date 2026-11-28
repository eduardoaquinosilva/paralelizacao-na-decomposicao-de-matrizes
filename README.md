# Paralelização na Decomposição de Matrizes (Fatoração LU)

Projeto final da disciplina de **Computação Paralela** (UFERSA), cujo objetivo é resolver sistemas lineares densos $Ax = b$ por meio da **Decomposição LU com pivoteamento parcial ($PA = LU$)** em três paradigmas:

1. **Sequencial (Baseline $T_1$)** — Implementado
2. **Memória Compartilhada (OpenMP)** — Planejado
3. **Memória Distribuída (MPI)** — Planejado

---

## Arquitetura do Projeto

O código separa a infraestrutura compartilhada (estruturas de dados, geração determinística de sistemas, validação numérica e CLI) dos algoritmos de resolução, garantindo que todas as versões executem sobre exatamente os mesmos sistemas de entrada.

```text
.
├── include/
│   ├── linear_algebra.hpp   # Classe Matrix (row-major contígua) e tipo Vector
│   └── benchmark_utils.hpp  # Suíte de validação, gerador determinístico, resíduo e CLI
├── src/
│   └── lu_sequential.cpp    # Solver sequencial Right-Looking (PA = LU)
├── Makefile                 # Automação de compilação (-O3) e execução
└── README.md
```

---

## Decisões Técnicas

- Algoritmo Right-Looking In-Place: Armazena os multiplicadores de $L$ (com diagonal unitária implícita) e a matriz $U$ na própria matriz de trabalho, priorizando acesso contíguo em linha (row-major) para melhor aproveitamento de cache e compatibilidade com OpenMP e MPI.

- Pivoteamento Parcial ($PA = LU$): Troca de linhas pelo maior elemento em módulo na coluna pivô para garantir estabilidade numérica e evitar divisões por zero.

- Validação Numérica: Calculada pela norma infinito do resíduo $\|Ax - b\|_\infty$ e pelo resíduo relativo $\frac{\|Ax - b\|_\infty}{\|A\|_\infty \|x\|_\infty + \|b\|_\infty}$ (critério de aprovação: $< 10^{-11}$).

- Reprodutibilidade: O modo `--benchmark` utiliza `std::mt19937_64` com semente fixa (`seed`), garantindo a mesma matriz $A$ e o mesmo vetor $b$ em todas as execuções e versões paralelas.

---

## Pré-requisitos

- Compilador C++17 (`g++` / GCC) com suporte a OpenMP (`-fopenmp`)

- OpenMPI (`mpic++` e `mpirun`) — necessário nas próximas etapas

- `make`

---

## Como Compilar e Executar

Versão Sequencial

```bash
# Compilar
make seq

# Executar suíte de validação (casos pequenos 3x3, pivô nulo e 10x10)
make validate-seq

# Executar benchmark determinístico (N x N com semente fixa)
make bench-seq N=1000 SEED=42
make bench-seq N=2000 SEED=42

# Limpar binários gerados
make clean
```

Também é possível invocar o binário diretamente:

```bash
./bin/lu_sequential --validate
./bin/lu_sequential --benchmark 1000 42
./bin/lu_sequential --help
```

---

## Resultados Iniciais (Baseline Sequencial)

Execuções realizadas em ambiente Linux (WSL Ubuntu) compilado com `-O3 -std=c++17` (`seed=42`):

| **Dimensão (N)** | **Fatoração LU (s)** | **Substituições (s)** | **Tempo Total T1 (s)** | **Resíduo Relativo** | **Status** |
|:----------------:|:--------------------:|:---------------------:|:----------------------:|:--------------------:|:----------:|
| 1000             | 0.137463             | 0.001223              | 0.138686               | 6.620e-16            | APROVADO   |
| 2000             | 2.492097             | 0.004934              | 2.497031               | 1.531e-15            | APROVADO   |

---

## Roadmap

- [x] Etapa 1 — Base e Versão Sequencial: Infraestrutura modular, Right-Looking LU com pivoteamento parcial ($PA = LU$), validação por resíduo e baseline $T_1$.

- [ ] Etapa 2 — Versão Paralela com OpenMP.

- [ ] Etapa 3 — Versão Paralela com MPI.

- [ ] Etapa 4 — Análise Comparativa: Consolidação das métricas de desempenho ($T_1$, $T_p$, $S_p$, $E_p$) entre as três implementações.
