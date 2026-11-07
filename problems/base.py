from abc import ABC, abstractmethod




class Problem(ABC):
    def __init__(self, dimension=10):
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise TypeError("Dimension must be an integer")

        if dimension <= 0:
            raise ValueError("Dimension must be positive")
                

        self.dimension = dimension
        self.bounds = [(-5.12, 5.12)] * dimension
    @abstractmethod
    def evaluate(self,x):
        pass