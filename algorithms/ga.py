from typing import List, Optional, Tuple, Any
import numpy as np
from .base import Algorithm


class GeneticAlgorithm(Algorithm):
    """
    Генетичний алгоритм (Real-Coded GA).
    Використовує турнірну селекцію, рівномірне/арифметичне схрещування,
    гаусову мутацію та збереження елітних особин.
    """

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        mutation_scale: float = 0.1,
        tournament_size: int = 3,
        elitism: int = 2,
        seed: Optional[int] = None,
        **kwargs
    ):
        super().__init__(
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            name="GA",
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            mutation_scale=mutation_scale,
            tournament_size=tournament_size,
            elitism=elitism,
            **kwargs
        )
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_scale = mutation_scale
        self.tournament_size = max(2, min(tournament_size, self.pop_size))
        self.elitism = max(1, min(elitism, self.pop_size - 1))

    def _tournament_selection(self, fitness: np.ndarray, rng: np.random.Generator) -> int:
        candidates = rng.integers(0, self.pop_size, size=self.tournament_size)
        best_idx = candidates[np.argmin(fitness[candidates])]
        return int(best_idx)

    def _optimize(
        self, problem: Any, rng: np.random.Generator
    ) -> Tuple[np.ndarray, float, List[float], int]:
        dim, lb, ub = self._extract_problem_spec(problem)
        span = ub - lb

        # Ініціалізація початкової популяції
        population = rng.uniform(lb, ub, size=(self.pop_size, dim))
        fitness, n_evals = self._evaluate_population(problem, population)

        best_idx = int(np.argmin(fitness))
        best_solution = population[best_idx].copy()
        best_fitness = float(fitness[best_idx])

        history: List[float] = []

        for _ in range(self.max_iter):
            # Сортування для елітизму
            sorted_indices = np.argsort(fitness)
            new_population = np.empty_like(population)

            # Перенесення еліти в наступне покоління
            new_population[:self.elitism] = population[sorted_indices[:self.elitism]]

            # Генерація решти нащадків
            idx = self.elitism
            while idx < self.pop_size:
                p1_idx = self._tournament_selection(fitness, rng)
                p2_idx = self._tournament_selection(fitness, rng)
                parent1, parent2 = population[p1_idx], population[p2_idx]

                # Схрещування (арифметичне з випадковою вагою alpha)
                if rng.random() < self.crossover_rate:
                    alpha = rng.uniform(0.0, 1.0, size=dim)
                    child1 = alpha * parent1 + (1.0 - alpha) * parent2
                    child2 = (1.0 - alpha) * parent1 + alpha * parent2
                else:
                    child1, child2 = parent1.copy(), parent2.copy()

                # Мутація (гаусова відносно ширини діапазону змінних)
                for child in (child1, child2):
                    if idx >= self.pop_size:
                        break
                    mut_mask = rng.random(size=dim) < self.mutation_rate
                    if np.any(mut_mask):
                        noise = rng.normal(0.0, self.mutation_scale, size=dim) * span
                        child[mut_mask] += noise[mut_mask]
                    new_population[idx] = np.clip(child, lb, ub)
                    idx += 1

            population = new_population
            fitness, evals = self._evaluate_population(problem, population)
            n_evals += evals

            current_best_idx = int(np.argmin(fitness))
            if fitness[current_best_idx] < best_fitness:
                best_fitness = float(fitness[current_best_idx])
                best_solution = population[current_best_idx].copy()

            history.append(best_fitness)

        return best_solution, best_fitness, history, n_evals