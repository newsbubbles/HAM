"""
Base classes for HAM components.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Union


class BaseAttractorLayer(ABC):
    """
    Abstract base class for all attractor layers in HAM.
    
    Defines the common interface that all attractor layers must implement:
    - step(): advance the dynamical system by one time step
    - reset_state(): reset internal state
    - get_state_vector(): get flattened state for readout
    """
    
    def __init__(self, num_nodes: int, state_dim: int, input_dim: int):
        self.num_nodes = num_nodes
        self.state_dim = state_dim 
        self.input_dim = input_dim
        self.state = None
        
    @abstractmethod
    def step(self, u_t: np.ndarray) -> np.ndarray:
        """
        Advance the dynamical system by one time step.
        
        Args:
            u_t: Input vector at time t, shape (input_dim,)
            
        Returns:
            Updated state, shape (num_nodes, state_dim)
        """
        pass
        
    @abstractmethod
    def reset_state(self, batch_size: int = 1) -> None:
        """
        Reset the internal state of the layer.
        
        Args:
            batch_size: Number of parallel sequences (for future batching support)
        """
        pass
        
    @abstractmethod
    def get_state_vector(self) -> np.ndarray:
        """
        Get the flattened state vector for readout.
        
        Returns:
            Flattened state vector, shape (num_nodes * state_dim,)
        """
        pass
        
    @property
    def output_dim(self) -> int:
        """Output dimension of the flattened state vector."""
        return self.num_nodes * self.state_dim
