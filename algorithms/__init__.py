from .base import Algorithm, OptimizationResult
from .ga import GeneticAlgorithm
from .pso import ParticleSwarmOptimization
from .de import DifferentialEvolution

# Короткі аліаси для зручності
GA = GeneticAlgorithm
PSO = ParticleSwarmOptimization
DE = DifferentialEvolution

__all__ = [
    "Algorithm",
    "OptimizationResult",
    "GeneticAlgorithm",
    "ParticleSwarmOptimization",
    "DifferentialEvolution",
    "GA",
    "PSO",
    "DE",
]