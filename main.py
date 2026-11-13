import argparse
import sys
from pathlib import Path

from algorithms import GeneticAlgorithm, ParticleSwarmOptimization, DifferentialEvolution
from problems import SphereProblem, RastriginProblem
from experiments import run_all_experiments, export_summary_tables, generate_all_plots


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Spustenie experimentov pre HOP Zadanie 1")
    parser.add_argument("--runs", type=int, default=30, help="Počet behov")
    parser.add_argument("--generations", type=int, default=100, help="Počet iterácií (max_iter)")
    parser.add_argument("--pop-size", type=int, default=50, help="Veľkosť populácie")
    parser.add_argument("--dimension", type=int, default=10, help="Dimenzia úloh")
    parser.add_argument("--seed", type=int, default=42, help="Základný seed")
    parser.add_argument("--output-dir", type=str, default="results", help="Priečinok na uloženie")
    parser.add_argument("--no-plots", action="store_true", help="Negenerovať grafy")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    problems = [
        SphereProblem(dimension=args.dimension),
        RastriginProblem(dimension=args.dimension),
    ]

    algorithms_config = [
        {"cls": GeneticAlgorithm, "name": "GA", "params": {"pop_size": args.pop_size, "max_iter": args.generations}},
        {"cls": ParticleSwarmOptimization, "name": "PSO", "params": {"pop_size": args.pop_size, "max_iter": args.generations}},
        {"cls": DifferentialEvolution, "name": "DE", "params": {"pop_size": args.pop_size, "max_iter": args.generations}},
    ]

    print(f"Spustenie: {len(algorithms_config)} algoritmy × {len(problems)} úlohy, po {args.runs} behov...")
    df, raw_results = run_all_experiments(algorithms_config, problems, n_runs=args.runs, base_seed=args.seed)

    export_summary_tables(df, output_dir=args.output_dir)

    if not args.no_plots:
        generate_all_plots(raw_results, output_dir=args.output_dir)

    print("\n=== VÝSLEDKY EXPERIMENTOV ===")
    try:
        print(df.to_markdown(index=False))
    except (ImportError, Exception):
        print(df.to_string(index=False))

    print(f"\nVšetky artefakty boli uložené do: {args.output_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
