# Paralelização na Decomposição de Matrizes (Fatoração LU)

Projeto final da disciplina de **Computação Paralela** (UFERSA), cujo objetivo é resolver sistemas lineares densos \(Ax = b\) por meio da **Decomposição LU com pivoteamento parcial (\(PA = LU\))** em três paradigmas:

1. **Sequencial (Baseline $T_1$)** — Implementado
2. **Memória Compartilhada (OpenMP)** — Implementado
3. **Memória Distribuída (MPI)** — Implementado

---

## Arquitetura do Projeto

O código separa a infraestrutura compartilhada (estruturas de dados, geração determinística de sistemas, validação numérica e CLI) dos algoritmos de resolução, garantindo que todas as versões executem sobre exatamente os mesmos sistemas de entrada.

```text
.
├── include/
│   ├── linear_algebra.hpp   # Classe Matrix (row-major contígua) e tipo Vector
│   └── benchmark_utils.hpp  # Suíte de validação, gerador determinístico, resíduo e CLI
├── src/
│   ├── lu_sequential.cpp    # Solver sequencial Right-Looking (PA = LU)
│   ├── lu_openmp.cpp        # Solver paralelo OpenMP
│   └── lu_mpi.cpp           # Solver distribuído MPI (Right-Looking Cíclico 1D)
├── Makefile                 # Automação de compilação (-O3) e execução
└── README.md
```

## Decisões Técnicas (Sequencial)

- **Algoritmo Right-Looking In-Place:** Armazena os multiplicadores de \(L\) (com diagonal unitária implícita) e a matriz \(U\) na própria matriz de trabalho, priorizando acesso contíguo em linha (row-major) para melhor aproveitamento de cache e compatibilidade com OpenMP e MPI.

- **Pivoteamento Parcial (\(PA = LU\)):** Troca de linhas pelo maior elemento em módulo na coluna pivô para garantir estabilidade numérica e evitar divisões por zero.

- **Validação Numérica:** Calculada pela norma infinito do resíduo $`\|Ax - b\|_\infty`$ e pelo resíduo relativo $`\frac{\|Ax - b\|_\infty}{\|A\|_\infty \|x\|_\infty + \|b\|_\infty}`$ (critério de aprovação: $< 10^{-11}$).

- **Reprodutibilidade:** O modo `--benchmark` utiliza `std::mt19937_64` com semente fixa (`seed`), garantindo a mesma matriz \(A\) e o mesmo vetor $b$ em todas as execuções e versões paralelas.

## Decisões Técnicas (OpenMP)

- **Uso do metodo Doolittle:** Calcula a cada passo l de forma paralela todos elementos abaixo da da diagonal de L[l][l] e na frente da diagonal de U[l][l], priorizando que cada thread calcule um unico elemento de L e U por vez.

- **Colunas de U contígua na memoria:** Troca as colunas e linhas (inline) na parte do U de forma a deixar as colunas dele contigua na memoria antes de fazer a fatoração por causa que a maioria dos acessos no U era percorrendo a coluna, depois da fatoração a troca é realizada novamente para que os elementos fiquem no lugar esperado, permitindo melhora na eficiencia sem quebrar o layout da matriz fora da função.

## Decisões Técnicas (MPI)

- **Distribuição Cíclica 1D por Linhas (`g % size`):** Garante balanceamento de carga contínuo conforme a submatriz ativa encolhe a cada passo \(k\), evitando ociosidade precoce dos processos de menor *rank* e suportando qualquer \(N\) (incluindo \(N < P\) e \(N \bmod P \ne 0\)).

- **Pivoteamento Parcial Distribuído:** Busca do pivô global via `MPI_Allreduce` com `MPI_MAXLOC` (`MPI_DOUBLE_INT`), troca de linhas livre de *deadlock* via `MPI_Sendrecv` (permutando `localB` em conjunto para obter \(Pb\) *in-place*) e difusão econômica da fatia ativa da linha pivô (`k..n-1`) via `MPI_Bcast`.

- **Substituições Distribuídas (*Fan-Out*):** Resolve \(Ly = Pb\) e \(Ux = y\) mantendo a matriz \(LU\) particionada em \(O(n^2/p)\) por processo, sem nunca reconstruí-la no processo raiz.

## Pré-requisitos

- Compilador C++17 (`g++` / GCC) com suporte a OpenMP (`-fopenmp`)

- OpenMPI (`mpic++` e `mpirun`)

- `make`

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

Versão Paralela com Memória Distribuída (MPI)

```bash
# Compilar
make mpi

# Executar suíte de validação com 4 processos
make validate-mpi NP=4

# Executar benchmarks determinísticos variando o número de processos
make bench-mpi N=1000 SEED=42 NP=2
make bench-mpi N=1000 SEED=42 NP=4

make bench-mpi N=2000 SEED=42 NP=1
make bench-mpi N=2000 SEED=42 NP=2
make bench-mpi N=2000 SEED=42 NP=4

# Limpar binários gerados
make clean
```

## Resultados de Desempenho e Gráficos

Experimentos executados em ambiente Linux (Archlinux) sobre Intel Core i7-10750H (6 núcleos físicos / 12 threads, cache L3 de 12 MiB), compilados com `-O3 -std=c++17` e semente determinística `seed = 42`. Todas as 50 execuções (`N = 1000` a `10000`) passaram na validação numérica com resíduo relativo $\le 5{,}71 \times 10^{-15}$.

> Os dados completos estão registrados em [`results/benchmarks.csv`](results/benchmarks.csv) e podem ser reproduzidos/atualizados (inclusive após a integração do OpenMP) via `scripts/run_benchmarks.py` e `scripts/plot_benchmarks.py`.

### Tabela Resumida (Tempo Total do Solver em segundos)

| Dimensão ($N$) | Sequencial ($T_1$) | MPI `p=1` | MPI `p=2` | MPI `p=3` | MPI `p=4` | $S_4$ (MPI) | Resíduo Relativo (MPI) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | 0.1286 | 0.1347 | 0.0762 | 0.0486 | 0.0596 | 2.16× | 8.087e-16 |
| 2000 | 2.7659 | 3.1113 | 2.6938 | 2.5696 | 2.4745 | 1.12× | 1.282e-15 |
| 3000 | 7.8913 | 7.9905 | 7.8149 | 7.8657 | 7.9674 | 0.99× | 2.126e-15 |
| 4000 | 19.6087 | 22.3278 | 21.4081 | 23.0494 | 23.8344 | 0.82× | 2.467e-15 |
| 5000 | 47.8256 | 41.6403 | 40.4731 | 41.3648 | 46.8447 | 1.02× | 2.856e-15 |
| 6000 | 74.2681 | 71.8757 | 70.3854 | 73.4146 | 78.0657 | 0.95× | 5.164e-15 |
| 7000 | 113.1279 | 113.8524 | 116.6967 | 116.5115 | 124.1792 | 0.91× | 4.534e-15 |
| 8000 | 177.9930 | 169.6659 | 166.3883 | 181.3902 | 186.2616 | 0.96× | 4.468e-15 |
| 9000 | 252.3300 | 242.0903 | 239.6859 | 257.4232 | 261.7444 | 0.96× | 5.707e-15 |
| 10000 | 348.0844 | 338.1563 | 339.2155 | 360.3108 | 371.0662 | 0.94× | 4.255e-15 |

### Comparação entre Algoritmos ($N = 1000 \dots 10000$)
![Comparação de Tempo de Execução](docs/charts/01_comparacao_algoritmos.png)

### Escalabilidade por Número de Threads / Processos ($p = 1, 2, 3, 4$)
![Escalabilidade por Workers](docs/charts/02_escalabilidade_workers.png)

### Aceleração (*Speedup*) e Eficiência Paralela
![Speedup e Eficiência](docs/charts/03_speedup_eficiencia.png)

### Análise Preliminar (Sequencial vs. MPI em Máquina Única)
* **Complexidade $O(n^3)$ confirmada:** De $N = 2000$ para $N = 10\,000$, o tempo sequencial cresceu $125{,}85\times$, praticamente idêntico ao fator teórico $5^3 = 125\times$.
* **Gargalo de memória fora de um cluster real:** Enquanto $N = 1000$ ($\approx 7{,}6\text{ MiB}$) cabe na cache L3 de $8\text{ MiB}$ e apresenta ganho claro com MPI, para $N \ge 2000$ a matriz excede a L3 (chegando a $800\text{ MB}$ em $N = 10\,000$). Como todos os processos MPI compartilham a mesma RAM física em um único computador e pagam o *overhead* de $N$ sincronizações coletivas (`MPI_Allreduce` + `MPI_Bcast`), o desempenho satura no barramento de memória (*memory-bound*) — comportamento esperado fora de um *cluster* físico distribuído.
* **Custo residual das substituições e distribuição:** Em $N = 10\,000$ (`p=4`), a distribuição cíclica em lotes (`MPI_Scatterv`) levou `1.71 s` e as substituições *fan-out* levaram apenas `0.60 s` (< 0,2% do tempo total).

> **Observação sobre escalabilidade em máquina única:** *Para $`N = 1000`$, a matriz ($`\approx 7{,}6\,\text{MiB}`$) cabe na cache L3 de $`8\,\text{MiB}`$, permitindo $`1{,}97\times`$ de speedup com 4 processos. Em $`N = 2000`$, a matriz ($`\approx 30{,}5\,\text{MiB}`$) excede a cache L3; como todos os processos MPI executam no mesmo host compartilhando o único barramento de RAM e somando o overhead de 2000 sincronizações coletivas (`MPI_Allreduce` + `MPI_Bcast`), o algoritmo passa a ser limitado pela largura de banda de memória (memory-bound), comportamento esperado fora de um cluster físico distribuído.*


## Roadmap

- **[x] Etapa 1 — Base e Versão Sequencial:** Infraestrutura modular, Right-Looking LU com pivoteamento parcial ($PA = LU$), validação por resíduo e baseline $T_1$.

- **[x] Etapa 2 — Versão Paralela com OpenMP:** Calcula elementos abaixo e na frente da diagonal de forma paralela, linhas do L e colunas do U de forma continua na memoria.

- **[x] Etapa 3 — Versão Paralela com MPI:** Distribuição cíclica 1D por linhas, pivoteamento global (`MPI_Allreduce` + `MPI_MAXLOC`), troca de linhas com `MPI_Sendrecv` e substituições distribuídas *fan-out*.

- **[x] Etapa 4 — Análise Comparativa:** Consolidação das métricas de desempenho (\(T_1\), \(T_p\), \(S_p\), \(E_p\)) entre as implementações Sequencial, OpenMP e MPI.
