"""Gera graficos comparativos de desempenho (Tempo, Escalabilidade, Speedup e Eficiencia)."""

import argparse
import csv
import matplotlib.pyplot as plt
from collections import defaultdict
from pathlib import Path


def load_benchmark_data(csv_path: Path) -> dict:
    """Retorna estrutura data[algorithm][workers][n] = total_solver_sec."""
    data = defaultdict(lambda: defaultdict(dict))
    with csv_path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            algo = row["algorithm"]
            n = int(row["n"])
            workers = int(row["workers"])
            data[algo][workers][n] = float(row["total_solver_sec"])
    return data


def get_parallel_workers(data: dict) -> list:
    """Retorna a lista ordenada de todos os valores de p presentes em OpenMP/MPI."""
    workers = set()
    for algo in ("openmp", "mpi"):
        workers.update(data.get(algo, {}).keys())
    return sorted(workers) if workers else [1]


def plot_algorithm_comparison(data: dict, out_dir: Path, compare_workers: int) -> None:
    """Grafico 1: Sequencial vs OpenMP (p max) vs MPI (p max) em escala linear e logaritmica."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    series_specs = [
        ("sequential", 1, "Sequencial (T1)", "#1f2937", "o", "-"),
        ("openmp", compare_workers, f"OpenMP ({compare_workers} threads)", "#2563eb", "s", "-"),
        ("mpi", compare_workers, f"MPI ({compare_workers} processos)", "#dc2626", "^", "-"),
    ]

    for ax, use_log, title in zip(
        axes,
        [False, True],
        ["Escala Linear (Crescimento O(n³))", "Escala Logarítmica (Detalhe para N menor)"],
    ):
        for algo, w, label, color, marker, linestyle in series_specs:
            points = data.get(algo, {}).get(w, {})
            if not points:
                continue
            ns = sorted(points.keys())
            times = [points[n] for n in ns]
            ax.plot(
                ns,
                times,
                label=label,
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=2,
                markersize=6,
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Dimensão da Matriz (N)")
        ax.set_ylabel("Tempo Total do Solver (s)")
        if use_log:
            ax.set_yscale("log")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle(
        f"Comparação de Tempo de Execução — Decomposição LU (p = {compare_workers})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "01_comparacao_algoritmos.png", dpi=150)
    plt.close(fig)


def plot_worker_scaling(data: dict, out_dir: Path, workers_axis: list) -> None:
    """Grafico 2: Comparacao interna de 1..P threads/processos vs Sequencial."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    worker_colors = {
        1: "#94a3b8",
        2: "#0284c7",
        3: "#d97706",
        4: "#16a34a",
        5: "#9333ea",
        6: "#dc2626",
        7: "#0d9488",
        8: "#db2777",
    }
    worker_markers = {
        1: "o",
        2: "s",
        3: "D",
        4: "^",
        5: "v",
        6: "P",
        7: "X",
        8: "*",
    }

    seq_points = data.get("sequential", {}).get(1, {})
    min_w, max_w = workers_axis[0], workers_axis[-1]

    panels = [
        ("openmp", f"OpenMP — {min_w} a {max_w} Threads", "thread", "threads"),
        ("mpi", f"MPI — {min_w} a {max_w} Processos", "processo", "processos"),
    ]

    for ax, (algo, title, singular_unit, plural_unit) in zip(axes, panels):
        algo_data = data.get(algo, {})
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Dimensão da Matriz (N)")
        ax.grid(True, linestyle="--", alpha=0.4)

        if not algo_data:
            ax.text(
                0.5,
                0.5,
                f"Dados de {algo.upper()} ainda não coletados.\n"
                "Reexecute o script após a integração.",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
                color="#64748b",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f1f5f9", edgecolor="#cbd5e1"),
            )
            continue

        if seq_points:
            ns_seq = sorted(seq_points.keys())
            ax.plot(
                ns_seq,
                [seq_points[n] for n in ns_seq],
                label="Sequencial (T1)",
                color="#111827",
                linestyle="--",
                linewidth=2,
            )

        for w in sorted(algo_data.keys()):
            points = algo_data[w]
            ns = sorted(points.keys())
            times = [points[n] for n in ns]
            unit_label = singular_unit if w == 1 else plural_unit
            ax.plot(
                ns,
                times,
                label=f"{w} {unit_label}",
                color=worker_colors.get(w, "#475569"),
                marker=worker_markers.get(w, "o"),
                linewidth=2,
                markersize=5,
            )

        ax.legend()

    axes[0].set_ylabel("Tempo Total do Solver (s)")
    workers_str = ", ".join(str(w) for w in workers_axis)
    fig.suptitle(
        f"Escalabilidade por Número de Threads / Processos (p = {workers_str})",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "02_escalabilidade_workers.png", dpi=150)
    plt.close(fig)


def plot_speedup_efficiency(data: dict, out_dir: Path, workers_axis: list) -> None:
    """Grafico 3: Speedup (Sp) e Eficiencia (Ep) para tamanhos representativos de N."""
    seq_points = data.get("sequential", {}).get(1, {})
    if not seq_points:
        return

    all_ns = sorted(seq_points.keys())
    if len(all_ns) <= 3:
        selected_ns = all_ns
    else:
        selected_ns = [all_ns[0], all_ns[len(all_ns) // 2], all_ns[-1]]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax_speedup, ax_eff = axes

    ax_speedup.plot(workers_axis, workers_axis, linestyle="--", color="#9ca3af", label="Ideal (Sp = p)")
    ax_eff.axhline(100.0, linestyle="--", color="#9ca3af", label="Ideal (100%)")

    palette = ["#2563eb", "#ea580c", "#16a34a"]
    algo_styles = {"openmp": ("s", "-"), "mpi": ("^", "-.")}
    max_eff = 100.0

    for algo, (marker, linestyle) in algo_styles.items():
        algo_data = data.get(algo, {})
        if not algo_data:
            continue

        for idx, n in enumerate(selected_ns):
            t1 = seq_points.get(n)
            if not t1:
                continue

            ps = []
            speedups = []
            efficiencies = []
            for p in workers_axis:
                tp = algo_data.get(p, {}).get(n)
                if tp and tp > 0:
                    sp = t1 / tp
                    eff = (sp / p) * 100.0
                    ps.append(p)
                    speedups.append(sp)
                    efficiencies.append(eff)
                    max_eff = max(max_eff, eff)

            if ps:
                label = f"{algo.upper()} (N={n})"
                color = palette[idx % len(palette)]
                ax_speedup.plot(
                    ps,
                    speedups,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=2,
                    markersize=6,
                )
                ax_eff.plot(
                    ps,
                    efficiencies,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=2,
                    markersize=6,
                )

    ax_speedup.set_title("Aceleração (Speedup Sp = T1 / Tp)", fontsize=11, fontweight="bold")
    ax_speedup.set_xlabel("Número de Threads / Processos (p)")
    ax_speedup.set_ylabel("Speedup (Sp)")
    ax_speedup.set_xticks(workers_axis)
    ax_speedup.grid(True, linestyle="--", alpha=0.4)
    ax_speedup.legend(fontsize=8.5)

    ax_eff.set_title("Eficiência Paralela (Ep = Sp / p)", fontsize=11, fontweight="bold")
    ax_eff.set_xlabel("Número de Threads / Processos (p)")
    ax_eff.set_ylabel("Eficiência (%)")
    ax_eff.set_xticks(workers_axis)
    ax_eff.set_ylim(0, max(115.0, max_eff * 1.1))
    ax_eff.grid(True, linestyle="--", alpha=0.4)
    ax_eff.legend(fontsize=8.5)

    fig.suptitle(
        "Métricas de Desempenho Paralelo — Speedup e Eficiência",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "03_speedup_eficiencia.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera graficos a partir do CSV de benchmarks.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/benchmarks.csv"),
        help="Caminho do CSV de benchmarks.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/charts"),
        help="Diretorio onde os graficos PNG serao salvos.",
    )
    parser.add_argument(
        "--compare-workers",
        type=int,
        default=None,
        help="Valor de p usado no grafico 1 (padrao: maior p encontrado no CSV).",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Arquivo CSV nao encontrado: {args.input}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_benchmark_data(args.input)
    workers_axis = get_parallel_workers(data)
    compare_workers = args.compare_workers or workers_axis[-1]

    plot_algorithm_comparison(data, args.out_dir, compare_workers=compare_workers)
    plot_worker_scaling(data, args.out_dir, workers_axis=workers_axis)
    plot_speedup_efficiency(data, args.out_dir, workers_axis=workers_axis)

    print(
        f"Graficos gerados com sucesso em: {args.out_dir}/ "
        f"(workers detectados: {workers_axis}, comparacao principal: p={compare_workers})"
    )


if __name__ == "__main__":
    main()
