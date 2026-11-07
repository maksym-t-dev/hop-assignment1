from .base import Problem
import math

class SphereProblem(Problem):
    """Sphere minimization problem: sum of squared coordinates.

    The global minimum is 0.0 at the zero vector.
    """

    name = "Sphere"
    optimal_value = 0.0
    def evaluate(self,x):
        if len(x) != self.dimension:
            raise ValueError("Vector length must match the problem dimension")
        total = 0.0
        for num in x:
            if not math.isfinite(num):
                raise ValueError("Coordinates must be finite numbers")
            total += num ** 2
        return total

if __name__ == "__main__":
    problem = SphereProblem(dimension=3)
    print(problem.evaluate([1,-2,2]))
    print(problem.evaluate([0,0,0]))
    print(problem.evaluate([1,3,6]))
    #problem = SphereProblem(dimension=-1)
    #print(problem.evaluate([0,1]))
