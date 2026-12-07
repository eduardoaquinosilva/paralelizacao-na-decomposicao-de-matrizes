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
├── docs/
│   └── charts/                  # Gráficos comparativos gerados automaticamente (PNG)
├── include/
│   ├── linear_algebra.hpp       # Classe Matrix (row-major contígua) e tipo Vector
│   └── benchmark_utils.hpp      # Suíte de validação, gerador determinístico, resíduo e CLI
├── results/
│   └── benchmarks.csv           # Resultados consolidados (130 execuções, N=1000..10000)
├── scripts/
│   ├── run_benchmarks.py        # Automação incremental de benchmarks (Seq, OpenMP e MPI)
│   └── plot_benchmarks.py       # Geração automática dos gráficos de desempenho
├── src/
│   ├── lu_sequential.cpp        # Solver sequencial Right-Looking (PA = LU)
│   ├── lu_openmp.cpp            # Solver paralelo OpenMP
│   └── lu_mpi.cpp               # Solver distribuído MPI (Right-Looking Cíclico 1D)
├── Makefile                     # Automação de compilação (-O3) e execução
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
# Compilar os três solvers (g++ / mpic++ com -O3 -std=c++17)
make all

# Executar suíte de validação (4 casos de teste)
make validate-seq
make validate-omp THREADS=6
make validate-mpi NP=6

# Executar benchmarks individuais
make bench-seq N=5000 SEED=42
make bench-omp N=5000 SEED=42 THREADS=6
make bench-mpi N=5000 SEED=42 NP=6

# Reproduzir bateria completa (N=1000..10000, p=1..6) e regerar os gráficos
python3 scripts/run_benchmarks.py --algorithms sequential openmp mpi --workers 1 2 3 4 5 6 --overwrite
python3 scripts/plot_benchmarks.py
```

## Resultados de Desempenho e Gráficos

Experimentos executados em ambiente Linux (Archlinux) sobre Intel Core i7-10750H (6 núcleos físicos / 12 threads, cache L3 de 12 MiB), compilados com `-O3 -std=c++17` e semente determinística `seed = 42`. Todas as **130 execuções** (`N = 1000` a `10000`, `p = 1..6`) passaram na validação numérica com resíduo relativo entre $4{,}85 \times 10^{-16}$ e $6{,}03 \times 10^{-15}$.

> Os dados completos estão registrados em [`results/benchmarks.csv`](results/benchmarks.csv) e podem ser reproduzidos/atualizados via `scripts/run_benchmarks.py` e `scripts/plot_benchmarks.py`.

### Comparação Geral — Sequencial vs. OpenMP (`p=6`) vs. MPI (`p=3` e `p=6`)

| Dimensão ($N$) | Sequencial ($T_1$) | OpenMP (`p=6`) | $S_6$ OpenMP | MPI (`p=3`)* | MPI (`p=6`) | $S_6$ MPI | Maior Resíduo Rel. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | 0.1027 s | 0.0598 s | 1.72× | 0.0429 s | **0.0346 s** | **2.97×** | 8.087e-16 |
| 2000 | 1.2775 s | **0.5305 s** | **2.41×** | 0.8177 s | 0.8424 s | 1.52× | 1.531e-15 |
| 3000 | 4.8911 s | **2.0055 s** | **2.44×** | 3.8763 s | 4.0430 s | 1.21× | 2.126e-15 |
| 4000 | 12.1658 s | **5.1914 s** | **2.34×** | 10.4112 s | 10.8037 s | 1.13× | 2.754e-15 |
| 5000 | 23.8532 s | **10.3599 s** | **2.30×** | 21.1360 s | 22.0982 s | 1.08× | 3.130e-15 |
| 6000 | 41.4940 s | **18.1153 s** | **2.29×** | 37.7178 s | 39.4436 s | 1.05× | 5.164e-15 |
| 7000 | 65.9731 s | **28.8547 s** | **2.29×** | 60.7885 s | 63.8410 s | 1.03× | 4.534e-15 |
| 8000 | 99.0222 s | **43.2745 s** | **2.29×** | 91.6263 s | 95.4883 s | 1.04× | 4.468e-15 |
| 9000 | 140.2021 s | **61.5466 s** | **2.28×** | 131.3716 s | 138.4303 s | 1.01× | 6.033e-15 |
| 10000 | 193.2577 s | **84.3905 s** | **2.29×** | 180.6901 s | 189.0221 s | 1.02× | 4.255e-15 |

*\*Nota: Para $N \ge 3000$, `p=3` representou o ponto ótimo do MPI em máquina única (chegando a `180.69 s` em $N=10000$, $S_3 = 1{,}07\times$). Em $N=1000$, o pico do MPI ocorreu em `p=5` (`0.0310 s`, $S_5 = 3{,}31\times$).*

### Escalabilidade Interna — OpenMP (`p = 1..6` threads, tempos em segundos)

| Dimensão ($N$) | `p=1` | `p=2` | `p=3` | `p=4` | `p=5` | `p=6` | $S_6$ Rel. ($T_{\text{OMP},1}/T_6$) | $E_6$ Rel. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | 0.2834 | 0.1484 | 0.1027 | 0.0817 | 0.0675 | 0.0598 | 4.74× | 78.9% |
| 2000 | 2.4742 | 1.3081 | 0.9218 | 0.7343 | 0.6088 | 0.5305 | 4.66× | 77.7% |
| 4000 | 20.8877 | 10.9390 | 7.6536 | 6.1941 | 5.5702 | 5.1914 | 4.02× | 67.1% |
| 6000 | 68.3307 | 36.5096 | 25.6422 | 20.8054 | 19.0871 | 18.1153 | 3.77× | 62.9% |
| 8000 | 160.8532 | 86.0329 | 60.2784 | 48.8611 | 45.3543 | 43.2745 | 3.72× | 62.0% |
| 10000 | 321.1875 | 166.7852 | 116.7344 | 94.4555 | 88.2443 | 84.3905 | 3.81× | 63.4% |

### Escalabilidade Interna — MPI (`p = 1..6` processos, tempos em segundos)

| Dimensão ($N$) | `p=1` | `p=2` | `p=3` | `p=4` | `p=5` | `p=6` | Melhor $S_p$ Abs. | $E_6$ Abs. |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1000 | 0.0933 | 0.0530 | 0.0429 | 0.0344 | 0.0310 | 0.0346 | 3.31× (`p=5`) | 49.4% |
| 2000 | 1.2711 | 0.9173 | 0.8177 | 0.8175 | 0.8349 | 0.8424 | 1.56× (`p=4`) | 25.3% |
| 4000 | 12.0845 | 10.4920 | 10.4112 | 10.4784 | 10.6714 | 10.8037 | 1.17× (`p=3`) | 18.8% |
| 6000 | 41.2736 | 37.9411 | 37.7178 | 37.9742 | 38.9373 | 39.4436 | 1.10× (`p=3`) | 17.5% |
| 8000 | 98.9079 | 92.1963 | 91.6263 | 92.5405 | 94.7218 | 95.4883 | 1.08× (`p=3`) | 17.3% |
| 10000 | 193.1552 | 181.0507 | 180.6901 | 183.2962 | 187.5115 | 189.0221 | 1.07× (`p=3`) | 17.0% |

### Comparação entre Algoritmos ($N = 1000 \dots 10000$)
![Comparação de Tempo de Execução](docs/charts/01_comparacao_algoritmos.png)

### Escalabilidade por Número de Threads / Processos ($p = 1 \dots 6$)
![Escalabilidade por Workers](docs/charts/02_escalabilidade_workers.png)

### Aceleração (*Speedup*) e Eficiência Paralela
![Speedup e Eficiência](docs/charts/03_speedup_eficiencia.png)

### Análise Técnica dos Resultados

* **Regime dentro da cache L3 ($N = 1000$, $\approx 7{,}6\text{ MiB} < 12\text{ MiB}$):** Sem o gargalo do barramento de RAM, o **MPI** atingiu o menor tempo absoluto da bateria (**`0.0310 s`** com `p=5`, $S_5 = 3{,}31\times$; e `0.0346 s` com `p=6`, $S_6 = 2{,}97\times$), superando o OpenMP (`0.0598 s` com `p=6`, $S_6 = 1{,}72\times$), que possui maior custo fixo por iteração em matrizes pequenas devido à reflexão antidiagonal e à busca paralela de pivô.
* **Regime fora da cache L3 ($N \ge 2000$, chegando a $800\text{ MB}$ em $N = 10\,000$):** O **OpenMP** assume a liderança com folga, finalizando $N = 10\,000$ em **`84.39 s`** contra `193.26 s` do Sequencial (**$2{,}29\times$ mais rápido**) e `189.02 s` do MPI com `p=6` (**$2{,}24\times$ mais rápido**).
  * **Por que o OpenMP venceu o *memory-bound*:** O algoritmo *Doolittle* refletido realiza produtos escalares **somente leitura** na matriz principal (8 bytes lidos por FMA, acumulando em registrador), gerando metade do tráfego de RAM do *Right-Looking* (16 bytes de leitura + *write-back* por FMA). Mesmo sendo mais lento em `p=1` (`321.19 s` vs. `193.26 s` do Sequencial), sua escalabilidade entre threads atingiu **$3{,}81\times$ de *speedup* relativo** em 6 núcleos ($63{,}4\%$ de eficiência relativa em $N = 10\,000$, chegando a $4{,}74\times$ / $78{,}9\%$ em $N = 1000$).
* **Comportamento do MPI em máquina única ($N \ge 3000$):** Como todos os processos MPI compartilham a mesma RAM física e executam *Right-Looking* sem bloqueio (alto tráfego de leitura/escrita), o barramento de memória satura rapidamente em `p=3` ($1{,}07\times$ a $1{,}26\times$). A partir de `p=4`, o *overhead* de $N$ chamadas coletivas (`MPI_Allreduce` + `MPI_Bcast`) somado à contenção de memória reduz ligeiramente o ganho ($1{,}02\times$ em $N = 10\,000$ com `p=6`) — comportamento esperado fora de um *cluster* físico distribuído com barramentos independentes por nó.
* **Custo residual de distribuição e substituições:** Em $N = 10\,000$ (`p=6`), as substituições triangulares representaram **$\le 0{,}05\%$** do tempo total nos três paradigmas (`0.096 s` Sequencial, `0.042 s` OpenMP, `0.056 s` MPI), e o `MPI_Scatterv` em lotes levou apenas **`0.29 s`** para distribuir os $800\text{ MB}$ entre os 6 processos.
* **Trabalhos futuros:** A adoção de fatoração em blocos (*Panel LU* / BLAS Nível 3) nos três paradigmas reduziria o tráfego de RAM em uma ordem de grandeza, deslocando a execução do regime *memory-bound* para *compute-bound* mesmo em matrizes grandes.

## Roadmap

- **[x] Etapa 1 — Base e Versão Sequencial:** Infraestrutura modular, Right-Looking LU com pivoteamento parcial ($PA = LU$), validação por resíduo e baseline $T_1$.

- **[x] Etapa 2 — Versão Paralela com OpenMP:** Calcula elementos abaixo e na frente da diagonal de forma paralela, linhas do L e colunas do U de forma continua na memoria.

- **[x] Etapa 3 — Versão Paralela com MPI:** Distribuição cíclica 1D por linhas, pivoteamento global (`MPI_Allreduce` + `MPI_MAXLOC`), troca de linhas com `MPI_Sendrecv` e substituições distribuídas *fan-out*.

- **[x] Etapa 4 — Análise Comparativa:** Consolidação final das 130 execuções ($N = 1000 \dots 10000$, $p = 1 \dots 6$), gráficos automáticos e análise de *Speedup* ($S_p$), *Eficiência* ($E_p$) e gargalos de memória.
