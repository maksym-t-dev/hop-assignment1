from typing import List, Optional, Tuple, Any
import numpy as np
from .base import Algorithm


class DifferentialEvolution(Algorithm):
    """
    Диференціальна еволюція (Differential Evolution — схема DE/rand/1/bin).
    """

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 100,
        F: float = 0.8,
        CR: float = 0.9,
        seed: Optional[int] = None,
        **kwargs
    ):
        super().__init__(
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            name="DE",
            F=F,
            CR=CR,
            **kwargs
        )
        self.F = F
        self.CR = CR

    def _optimize(
        self, problem: Any, rng: np.random.Generator
    ) -> Tuple[np.ndarray, float, List[float], int]:
        dim, lb, ub = self._extract_problem_spec(problem)

        population = rng.uniform(lb, ub, size=(self.pop_size, dim))
        fitness, n_evals = self._evaluate_population(problem, population)

        best_idx = int(np.argmin(fitness))
        best_solution = population[best_idx].copy()
        best_fitness = float(fitness[best_idx])

        history: List[float] = []
        eval_fn = problem.evaluate

        for _ in range(self.max_iter):
            trial_population = np.empty_like(population)

            for i in range(self.pop_size):
                # Вибір 3 випадкових різних індексів r1, r2, r3 != i
                candidates = np.delete(np.arange(self.pop_size), i)
                r1, r2, r3 = rng.choice(candidates, size=3, replace=False)

                # Мутація: v = x_r1 + F * (x_r2 - x_r3)
                mutant = population[r1] + self.F * (population[r2] - population[r3])
                mutant = np.clip(mutant, lb, ub)

                # Біноміальне схрещування
                cross_points = rng.random(size=dim) < self.CR
                j_rand = int(rng.integers(0, dim))
                cross_points[j_rand] = True

                trial = np.where(cross_points, mutant, population[i])
                trial_population[i] = trial

            # Оцінка пробної популяції та жадібний відбір
            trial_fitness = np.array([float(eval_fn(ind)) for ind in trial_population], dtype=float)
            n_evals += self.pop_size

            improved = trial_fitness <= fitness
            population[improved] = trial_population[improved]
            fitness[improved] = trial_fitness[improved]

            current_best_idx = int(np.argmin(fitness))
            if fitness[current_best_idx] < best_fitness:
                best_fitness = float(fitness[current_best_idx])
                best_solution = population[current_best_idx].copy()

            history.append(best_fitness)

        return best_solution, best_fitness, history, n_evals