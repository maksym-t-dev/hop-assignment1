import math
from .base import Problem


class RastriginProblem(Problem):
    """Rastrigin minimization problem with many local minima.

    The global minimum is 0.0 at the zero vector.
    """

    name = "Rastrigin"
    optimal_value = 0.0
    def evaluate(self, x):
        if len(x) != self.dimension:
            raise ValueError("Vector length must match the problem dimension")
        total = 10 * self.dimension
        for num in x:
            if not math.isfinite(num):
                raise ValueError("Coordinates must be finite numbers")
            total += num ** 2 - 10 * math.cos(2*math.pi * num)
        return total

if __name__ == "__main__":
    problem = RastriginProblem(dimension=2)
    print(problem.evaluate([0,0]))
    print(problem.evaluate([1,1]))
    print(problem.evaluate([0.5,0.5]))
    #print(problem.evaluate([0]))
    #problem = RastriginProblem(dimension=-1)
