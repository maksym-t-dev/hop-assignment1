import time
import pytest
import numpy as np
import pandas as pd

from algorithms import DifferentialEvolution, GeneticAlgorithm
from problems import SphereProblem, RastriginProblem
from experiments.runner import (
    execute_single_run,
    run_experiment_series,
    compute_metrics,
    run_all_experiments,
)


def test_compute_metrics_accuracy():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    m = compute_metrics(data)

    assert m["Best"] == 1.0
    assert m["Worst"] == 5.0
    assert m["Mean"] == 3.0
    assert m["Median"] == 3.0
    assert np.isclose(m["Std"], np.std(data, ddof=1))


def test_pipeline_smoke_minimal_run():
    prob = SphereProblem(dimension=2)
    cfg = [{"cls": DifferentialEvolution, "name": "DE", "params": {"pop_size": 4, "max_iter": 3}}]
    df, raw = run_all_experiments(cfg, [prob], n_runs=2, base_seed=42)

    assert len(df) == 1
    series = raw[("DE", "Sphere")]
    assert len(series.final_fitnesses) == 2
    assert series.history_matrix.shape == (2, 3)


def test_summary_schema_and_integrity():
    prob = SphereProblem(dimension=2)
    cfg = [{"cls": DifferentialEvolution, "name": "DE", "params": {"pop_size": 4, "max_iter": 3}}]
    df, _ = run_all_experiments(cfg, [prob], n_runs=2, base_seed=42)

    required = {"Algorithm", "Problem", "Best", "Worst", "Mean", "Std", "Median"}
    assert required.issubset(set(df.columns))
    assert df[list(required)].isna().sum().sum() == 0

    row = df.iloc[0]
    assert row["Best"] <= row["Median"] <= row["Worst"]
    assert row["Best"] <= row["Mean"] <= row["Worst"]
    assert row["Std"] >= 0.0


def test_reproducibility_deterministic_seeds():
    prob = SphereProblem(dimension=2)
    cfg = [{"cls": DifferentialEvolution, "name": "DE", "params": {"pop_size": 4, "max_iter": 3}}]

    df1, _ = run_all_experiments(cfg, [prob], n_runs=2, base_seed=999)
    df2, _ = run_all_experiments(cfg, [prob], n_runs=2, base_seed=999)

    cols = ["Best", "Worst", "Mean", "Std", "Median"]
    pd.testing.assert_frame_equal(df1[cols], df2[cols])


def test_execution_speed_under_two_seconds():
    t0 = time.perf_counter()

    prob = SphereProblem(dimension=2)
    cfg = [{"cls": DifferentialEvolution, "name": "DE", "params": {"pop_size": 4, "max_iter": 3}}]
    run_all_experiments(cfg, [prob], n_runs=2, base_seed=1)

    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Príliš pomalé: {elapsed:.2f} s"
