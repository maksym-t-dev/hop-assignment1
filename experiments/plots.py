from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt

from .runner import SeriesResult


def set_plotting_style() -> None:
    plt.rcParams.update({
        "figure.figsize": (8, 5),
        "figure.dpi": 300,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def plot_convergence_curves(
    raw_results: Dict[Tuple[str, str], SeriesResult],
    problem_name: str,
    output_path: Optional[Path] = None,
    log_scale: bool = True,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 5))

    for (algo_name, prob), series in raw_results.items():
        if prob != problem_name:
            continue

        matrix = series.history_matrix
        mean_y = np.mean(matrix, axis=0)
        std_y = np.std(matrix, axis=0)
        x = np.arange(1, len(mean_y) + 1)

        (line,) = ax.plot(x, mean_y, label=algo_name)

        if log_scale:
            lower = np.maximum(mean_y - std_y, 1e-12)
            upper = np.maximum(mean_y + std_y, 1e-12)
        else:
            lower = mean_y - std_y
            upper = mean_y + std_y

        ax.fill_between(x, lower, upper, alpha=0.2, color=line.get_color())

    ax.set_xlabel("Generácia / Iterácia")
    ax.set_ylabel("Najlepšia hodnota f(x*)")
    ax.set_title(f"Konvergencia algoritmov pre úlohu {problem_name}")
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300)

    return fig


def plot_fitness_boxplots(
    raw_results: Dict[Tuple[str, str], SeriesResult],
    problem_name: str,
    output_path: Optional[Path] = None,
    log_scale: bool = True,
) -> plt.Figure:
    algo_names: List[str] = []
    data: List[List[float]] = []

    for (algo_name, prob), series in raw_results.items():
        if prob == problem_name:
            algo_names.append(algo_name)
            data.append(series.final_fitnesses)

    fig, ax = plt.subplots(figsize=(7, 5))
    try:
        ax.boxplot(data, tick_labels=algo_names, patch_artist=True)
    except TypeError:
        ax.boxplot(data, labels=algo_names, patch_artist=True)

    ax.set_ylabel("Finálna hodnota fitnes")
    ax.set_title(f"Rozptyl výsledkov pre úlohu {problem_name}")
    if log_scale:
        ax.set_yscale("log")
    fig.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=300)

    return fig


def generate_all_plots(
    raw_results: Dict[Tuple[str, str], SeriesResult],
    output_dir: str = "results",
) -> List[Path]:
    set_plotting_style()

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    problems = sorted(list({prob for (_, prob) in raw_results.keys()}))

    for prob in problems:
        p_conv = out / f"convergence_{prob}.png"
        f1 = plot_convergence_curves(raw_results, prob, p_conv)
        plt.close(f1)
        saved.append(p_conv)

        p_box = out / f"boxplot_{prob}.png"
        f2 = plot_fitness_boxplots(raw_results, prob, p_box)
        plt.close(f2)
        saved.append(p_box)

    return saved
