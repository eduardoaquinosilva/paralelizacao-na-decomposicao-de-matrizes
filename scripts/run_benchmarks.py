"""Executa os benchmarks de LU (Sequencial, OpenMP e MPI) e salva incrementalmente em CSV."""

import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_SIZES = list(range(1000, 10001, 1000))
DEFAULT_WORKERS = [1, 2, 3, 4]
DEFAULT_SEED = 42

CSV_FIELDS = [
    "algorithm",
    "n",
    "workers",
    "seed",
    "factorization_sec",
    "substitution_sec",
    "total_solver_sec",
    "distribution_sec",
    "abs_residual",
    "rel_residual",
    "status",
]


def parse_solver_output(stdout_text: str) -> dict:
    """Extrai tempos, residuos e status da saida padrao dos binarios C++."""
    patterns = {
        "factorization_sec": r"Tempo de fatoracao LU:\s+([0-9.eE+-]+)\s+s",
        "substitution_sec": r"Tempo de substituicoes:\s+([0-9.eE+-]+)\s+s",
        "total_solver_sec": r"Tempo total do solver:\s+([0-9.eE+-]+)\s+s",
        "abs_residual": r"Residuo absoluto \|\|Ax-b\|\|:\s+([0-9.eE+-]+)",
        "rel_residual": r"Residuo relativo:\s+([0-9.eE+-]+)",
        "status": r"Status da validacao:\s+(\w+)",
    }

    parsed = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, stdout_text)
        if not match:
            raise ValueError(f"Campo '{key}' nao encontrado na saida do solver:\n{stdout_text}")
        parsed[key] = match.group(1) if key == "status" else float(match.group(1))

    dist_match = re.search(
        r"Tempo de distribuicao inicial \(Scatterv\):\s+([0-9.eE+-]+)\s+s", stdout_text
    )
    parsed["distribution_sec"] = float(dist_match.group(1)) if dist_match else 0.0
    return parsed


def load_existing_keys(csv_path: Path) -> set:
    """Carrega combinacoes (algorithm, n, workers, seed) ja registradas no CSV."""
    if not csv_path.exists():
        return set()

    existing = set()
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            existing.add(
                (row["algorithm"], int(row["n"]), int(row["workers"]), int(row["seed"]))
            )
    return existing


def append_row(csv_path: Path, row_data: dict) -> None:
    """Adiciona uma linha ao CSV criando o cabecalho se o arquivo ainda nao existir."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)


def run_single_benchmark(algorithm: str, n: int, workers: int, seed: int) -> dict:
    """Executa uma combinacao especifica do benchmark e retorna as metricas coletadas."""
    env = os.environ.copy()

    if algorithm == "sequential":
        cmd = ["./bin/lu_sequential", "--benchmark", str(n), str(seed)]
    elif algorithm == "openmp":
        env["OMP_NUM_THREADS"] = str(workers)
        cmd = ["./bin/lu_openmp", "--benchmark", str(n), str(seed)]
    elif algorithm == "mpi":
        cmd = ["mpirun", "-np", str(workers), "./bin/lu_mpi", "--benchmark", str(n), str(seed)]
    else:
        raise ValueError(f"Algoritmo desconhecido: {algorithm}")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    metrics = parse_solver_output(proc.stdout)

    if metrics["status"] != "APROVADO":
        raise RuntimeError(
            f"Validacao REPROVADA para {algorithm} (N={n}, p={workers}): "
            f"residuo relativo = {metrics['rel_residual']:.3e}"
        )

    return {
        "algorithm": algorithm,
        "n": n,
        "workers": workers,
        "seed": seed,
        **metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Coleta benchmarks dos solvers LU e salva incrementalmente em CSV."
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        choices=["sequential", "openmp", "mpi"],
        default=["sequential", "mpi"],
        help="Algoritmos a executar (padrao: sequential mpi).",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=DEFAULT_SIZES,
        help="Lista de dimensoes N (padrao: 1000 2000 ... 10000).",
    )
    parser.add_argument(
        "--workers",
        nargs="+",
        type=int,
        default=DEFAULT_WORKERS,
        help="Quantidade de threads/processos para OpenMP e MPI (padrao: 1 2 3 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Semente deterministica da matriz (padrao: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/benchmarks.csv"),
        help="Caminho do arquivo CSV de saida.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescreve o CSV existente em vez de retomar incrementalmente.",
    )
    args = parser.parse_args()

    if args.overwrite and args.output.exists():
        args.output.unlink()

    existing_keys = load_existing_keys(args.output)

    # Monta a fila ordenada por N crescente para gerar resultados rapidos logo no inicio
    tasks = []
    for n in args.sizes:
        for algo in args.algorithms:
            worker_list = [1] if algo == "sequential" else args.workers
            for w in worker_list:
                if (algo, n, w, args.seed) not in existing_keys:
                    tasks.append((algo, n, w))

    if not tasks:
        print("Todas as combinacoes solicitadas ja existem no CSV. Nada a executar.")
        return 0

    print(f"Iniciando {len(tasks)} execucoes de benchmark (salvando em {args.output})...\n")

    for idx, (algo, n, w) in enumerate(tasks, start=1):
        print(
            f"[{idx}/{len(tasks)}] Executando {algo.upper()} | N={n} | p={w} ...",
            end=" ",
            flush=True,
        )
        try:
            row = run_single_benchmark(algo, n, w, args.seed)
            append_row(args.output, row)
            print(
                f"OK ({row['total_solver_sec']:.4f} s | residuo rel.: {row['rel_residual']:.2e})"
            )
        except Exception as exc:
            print(f"ERRO: {exc}")
            return 1

    print("\nColeta finalizada com sucesso!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
