from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type
import numpy as np
import pandas as pd


@dataclass
class SeriesResult:
    algorithm_name: str
    problem_name: str
    final_fitnesses: List[float] = field(default_factory=list)
    histories: List[List[float]] = field(default_factory=list)
    runtimes: List[float] = field(default_factory=list)
    evaluations: List[int] = field(default_factory=list)
    seeds: List[int] = field(default_factory=list)

    @property
    def history_matrix(self) -> np.ndarray:
        return np.asarray(self.histories, dtype=float)


def execute_single_run(
    algorithm_cls: Type[Any],
    algorithm_params: Dict[str, Any],
    problem: Any,
    seed: int,
) -> Tuple[float, List[float], float, int]:
    params = dict(algorithm_params)
    params.pop("name", None)
    algo = algorithm_cls(seed=seed, **params)

    if hasattr(algo, "solve"):
        result = algo.solve(problem, seed=seed)
    elif hasattr(algo, "optimize"):
        result = algo.optimize(problem)
    else:
        raise AttributeError(f"The {algorithm_cls} algorithm does not have a solve() or optimize() method")

    best_fitness = float(result.best_fitness)
    history = list(result.history)
    execution_time = float(result.execution_time)
    n_evaluations = int(result.n_evaluations)

    return best_fitness, history, execution_time, n_evaluations


def run_experiment_series(
    algorithm_cls: Type[Any],
    algorithm_params: Dict[str, Any],
    problem: Any,
    n_runs: int = 30,
    base_seed: int = 42,
) -> SeriesResult:
    algo_name = algorithm_params.get("name") or getattr(algorithm_cls, "name", algorithm_cls.__name__)
    problem_name = getattr(problem, "name", problem.__class__.__name__)

    series = SeriesResult(algorithm_name=algo_name, problem_name=problem_name)

    for run_idx in range(n_runs):
        current_seed = base_seed + run_idx
        best_fitness, history, execution_time, n_evaluations = execute_single_run(
            algorithm_cls=algorithm_cls,
            algorithm_params=algorithm_params,
            problem=problem,
            seed=current_seed,
        )
        series.final_fitnesses.append(best_fitness)
        series.histories.append(history)
        series.runtimes.append(execution_time)
        series.evaluations.append(n_evaluations)
        series.seeds.append(current_seed)

    return series


def compute_metrics(
    fitnesses: List[float],
    runtimes: Optional[List[float]] = None,
    evaluations: Optional[List[int]] = None,
) -> Dict[str, float]:
    arr = np.asarray(fitnesses, dtype=float)
    metrics: Dict[str, float] = {
        "Best": float(np.min(arr)),
        "Worst": float(np.max(arr)),
        "Mean": float(np.mean(arr)),
        "Std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "Median": float(np.median(arr)),
    }

    if runtimes is not None and len(runtimes) > 0:
        metrics["Mean_Time_sec"] = float(np.mean(runtimes))

    if evaluations is not None and len(evaluations) > 0:
        metrics["Mean_Evals"] = float(np.mean(evaluations))

    return metrics


def run_all_experiments(
    algorithms_config: List[Dict[str, Any]],
    problems: List[Any],
    n_runs: int = 30,
    base_seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], SeriesResult]]:
    rows: List[Dict[str, Any]] = []
    raw_results: Dict[Tuple[str, str], SeriesResult] = {}

    for problem in problems:
        for config in algorithms_config:
            params = dict(config.get("params", {}))
            if "name" in config and "name" not in params:
                params["name"] = config["name"]
            series = run_experiment_series(
                algorithm_cls=config["cls"],
                algorithm_params=params,
                problem=problem,
                n_runs=n_runs,
                base_seed=base_seed,
            )
            raw_results[(series.algorithm_name, series.problem_name)] = series
            metrics = compute_metrics(
                fitnesses=series.final_fitnesses,
                runtimes=series.runtimes,
                evaluations=series.evaluations,
            )
            row = {
                "Algorithm": series.algorithm_name,
                "Problem": series.problem_name,
                **metrics,
            }
            rows.append(row)

    columns_order = [
        "Algorithm",
        "Problem",
        "Best",
        "Worst",
        "Mean",
        "Std",
        "Median",
        "Mean_Time_sec",
        "Mean_Evals",
    ]
    summary_df = pd.DataFrame(rows)
    existing_cols = [col for col in columns_order if col in summary_df.columns]
    remaining_cols = [col for col in summary_df.columns if col not in existing_cols]
    summary_df = summary_df[existing_cols + remaining_cols]

    return summary_df, raw_results


def export_summary_tables(
    df: pd.DataFrame,
    output_dir: str = "results",
    csv_filename: str = "summary_table.csv",
    md_filename: str = "summary_table.md",
) -> Tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_path = output_path / csv_filename
    md_path = output_path / md_filename

    df.to_csv(csv_path, index=False, float_format="%.6e")

    try:
        md_content = df.to_markdown(index=False)
    except (ImportError, Exception):
        cols = list(df.columns)
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        separator = "| " + " | ".join(["---"] * len(cols)) + " |"
        rows_str = [
            "| " + " | ".join(str(val) for val in row) + " |"
            for row in df.itertuples(index=False)
        ]
        md_content = "\n".join([header, separator] + rows_str) + "\n"

    md_path.write_text(md_content, encoding="utf-8")

    return csv_path, md_path
