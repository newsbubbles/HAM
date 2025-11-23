"""
HAM - Hypergraph Attractor Machine

A neural network architecture based on dynamical systems theory,
using structured hypergraphs of n-dimensional oscillators with learned attractor fields.
"""

__version__ = "0.1.0"
__author__ = "HAM Research Team"

from .core import *
from .layers import *
from .training import *

__all__ = [
    "HypergraphAttractorLayer",
    "AttractorStack", 
    "ReadoutHead",
    "ReservoirTrainer",
    "GradientTrainer",
]
