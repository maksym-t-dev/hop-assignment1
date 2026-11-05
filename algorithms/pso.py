from typing import List, Optional, Tuple, Any
import numpy as np
from .base import Algorithm


class ParticleSwarmOptimization(Algorithm):
    """
    Метод рою часток (Particle Swarm Optimization — PSO).
    Класична інерційна модель з когнітивною та соціальною компонентами.
    """

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 100,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max_ratio: float = 0.2,
        seed: Optional[int] = None,
        **kwargs
    ):
        super().__init__(
            pop_size=pop_size,
            max_iter=max_iter,
            seed=seed,
            name="PSO",
            w=w,
            c1=c1,
            c2=c2,
            v_max_ratio=v_max_ratio,
            **kwargs
        )
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.v_max_ratio = v_max_ratio

    def _optimize(
        self, problem: Any, rng: np.random.Generator
    ) -> Tuple[np.ndarray, float, List[float], int]:
        dim, lb, ub = self._extract_problem_spec(problem)
        span = ub - lb
        v_max = self.v_max_ratio * span

        # Ініціалізація позицій та швидкостей
        positions = rng.uniform(lb, ub, size=(self.pop_size, dim))
        velocities = rng.uniform(-v_max, v_max, size=(self.pop_size, dim))

        fitness, n_evals = self._evaluate_population(problem, positions)

        # Особисті найкращі позиції (pbest)
        pbest_positions = positions.copy()
        pbest_fitness = fitness.copy()

        # Глобальна найкраща позиція (gbest)
        gbest_idx = int(np.argmin(pbest_fitness))
        gbest_position = pbest_positions[gbest_idx].copy()
        gbest_fitness = float(pbest_fitness[gbest_idx])

        history: List[float] = []

        for _ in range(self.max_iter):
            r1 = rng.random(size=(self.pop_size, dim))
            r2 = rng.random(size=(self.pop_size, dim))

            # Оновлення швидкостей та позицій (повністю векторизовано)
            cognitive = self.c1 * r1 * (pbest_positions - positions)
            social = self.c2 * r2 * (gbest_position - positions)
            velocities = self.w * velocities + cognitive + social
            velocities = np.clip(velocities, -v_max, v_max)

            positions = positions + velocities
            positions = np.clip(positions, lb, ub)

            fitness, evals = self._evaluate_population(problem, positions)
            n_evals += evals

            # Оновлення pbest
            improved_mask = fitness < pbest_fitness
            pbest_positions[improved_mask] = positions[improved_mask]
            pbest_fitness[improved_mask] = fitness[improved_mask]

            # Оновлення gbest
            current_best_idx = int(np.argmin(pbest_fitness))
            if pbest_fitness[current_best_idx] < gbest_fitness:
                gbest_fitness = float(pbest_fitness[current_best_idx])
                gbest_position = pbest_positions[current_best_idx].copy()

            history.append(gbest_fitness)

        return gbest_position, gbest_fitness, history, n_evals