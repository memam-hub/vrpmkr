"""
Solution algorithms: each turns a scenario into a solution.
"""

from .base import SolutionAlgorithm
from .constructive import ConstructiveHeuristic

__all__ = ["ConstructiveHeuristic", "SolutionAlgorithm"]
