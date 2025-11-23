"""
Training algorithms for HAM networks.
"""

from .reservoir_trainer import ReservoirTrainer
from .gradient_trainer import GradientTrainer

__all__ = [
    "ReservoirTrainer",
    "GradientTrainer",
]
