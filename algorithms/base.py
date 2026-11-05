from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Any, Dict
import time
import numpy as np


@dataclass
class OptimizationResult:
    """Стандартизований результат роботи алгоритму оптимізації."""
    best_solution: np.ndarray          # Найкращий знайдений вектор параметрів x*
    best_fitness: float                # Значення цільової функції f(x*) (мінімізація)
    history: List[float]               # Найкращий фітнес на кожній ітерації (довжина == max_iter)
    n_evaluations: int                 # Загальна кількість викликів problem.evaluate()
    execution_time: float = 0.0        # Час виконання алгоритму в секундах
    algorithm_name: str = ""           # Назва алгоритму для звітів і графіків
    metadata: Dict[str, Any] = field(default_factory=dict)


class Algorithm(ABC):
    """Абстрактний базовий клас для всіх популяційних алгоритмів."""

    def __init__(
        self,
        pop_size: int = 50,
        max_iter: int = 100,
        seed: Optional[int] = None,
        name: Optional[str] = None,
        **kwargs
    ):
        # Підтримка аліасу population_size, якщо Учасник 3 передасть його з такою назвою
        if "population_size" in kwargs:
            pop_size = kwargs.pop("population_size")

        if pop_size < 4:
            raise ValueError("Розмір популяції (pop_size) має бути не менше 4.")
        if max_iter < 1:
            raise ValueError("Кількість ітерацій (max_iter) має бути не менше 1.")

        self.pop_size = int(pop_size)
        self.population_size = self.pop_size  # Аліас для сумісності
        self.max_iter = int(max_iter)
        self.seed = seed
        self.name = name or self.__class__.__name__
        self.params = kwargs

    def solve(self, problem: Any, seed: Optional[int] = None) -> OptimizationResult:
        """
        Публічний метод запуску оптимізації.
        Фіксує генератор випадкових чисел, вимірює час та викликає _optimize().
        """
        active_seed = seed if seed is not None else self.seed
        rng = np.random.default_rng(active_seed)

        start_time = time.perf_counter()
        best_sol, best_fit, history, n_evals = self._optimize(problem, rng)
        elapsed = time.perf_counter() - start_time

        return OptimizationResult(
            best_solution=np.asarray(best_sol, dtype=float),
            best_fitness=float(best_fit),
            history=[float(val) for val in history],
            n_evaluations=int(n_evals),
            execution_time=float(elapsed),
            algorithm_name=self.name,
            metadata={"pop_size": self.pop_size, "max_iter": self.max_iter, "seed": active_seed, **self.params}
        )

    @abstractmethod
    def _optimize(
        self, problem: Any, rng: np.random.Generator
    ) -> Tuple[np.ndarray, float, List[float], int]:
        """Внутрішня реалізація конкретного алгоритму."""
        pass

    @staticmethod
    def _extract_problem_spec(problem: Any) -> Tuple[int, np.ndarray, np.ndarray]:
        """
        Універсальне вилучення розмірності (dim) та меж (lb, ub) із об'єкта Problem.
        Підтримує різні варіанти реалізації від Учасника 2.
        """
        # 1. Визначаємо розмірність
        dim = getattr(problem, "dimension", getattr(problem, "dim", getattr(problem, "n_vars", None)))

        # 2. Визначаємо межі
        if hasattr(problem, "bounds") and problem.bounds is not None:
            bounds = np.asarray(problem.bounds, dtype=float)
            if bounds.ndim == 2 and bounds.shape[1] == 2:
                # Формат [(min, max), (min, max), ...]
                lb, ub = bounds[:, 0], bounds[:, 1]
                if dim is None:
                    dim = len(lb)
            elif bounds.ndim == 1 and bounds.size == 2:
                # Формат (min, max) однаковий для всіх вимірів
                if dim is None:
                    raise ValueError("Для скалярних bounds у Problem має бути вказаний атрибут dimension.")
                lb = np.full(dim, bounds[0], dtype=float)
                ub = np.full(dim, bounds[1], dtype=float)
            else:
                raise ValueError(f"Непідтримуваний формат problem.bounds із формою {bounds.shape}.")
        elif hasattr(problem, "lower_bound") and hasattr(problem, "upper_bound"):
            lb_raw = np.asarray(problem.lower_bound, dtype=float)
            ub_raw = np.asarray(problem.upper_bound, dtype=float)
            if lb_raw.ndim == 0:
                if dim is None:
                    raise ValueError("У Problem має бути атрибут dimension.")
                lb = np.full(dim, lb_raw, dtype=float)
                ub = np.full(dim, ub_raw, dtype=float)
            else:
                lb, ub = lb_raw, ub_raw
                if dim is None:
                    dim = len(lb)
        else:
            # Якщо це дискретна задача (наприклад, Knapsack) без явних bounds, ставимо [0, 1]
            if dim is None:
                raise AttributeError("Об'єкт Problem повинен мати атрибути 'dimension' та 'bounds'.")
            lb = np.zeros(dim, dtype=float)
            ub = np.ones(dim, dtype=float)

        return int(dim), lb, ub

    @staticmethod
    def _evaluate_population(problem: Any, population: np.ndarray) -> Tuple[np.ndarray, int]:
        """Обчислює фітнес для всієї популяції та повертає масив значень і кількість викликів."""
        eval_fn = getattr(problem, "evaluate", problem if callable(problem) else None)
        if eval_fn is None:
            raise AttributeError("Об'єкт Problem повинен мати метод evaluate(x).")

        fitness = np.array([float(eval_fn(ind)) for ind in population], dtype=float)
        return fitness, len(population)