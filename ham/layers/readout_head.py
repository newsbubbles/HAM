"""
Readout head for extracting predictions from attractor states.
"""

import numpy as np
from typing import Optional, Union


class ReadoutHead:
    """
    Linear readout head for extracting predictions from attractor layer states.
    
    This implements the final prediction layer that maps from the distributed
    attractor state to the target prediction space. Can be trained via:
    - Ridge regression (closed-form, reservoir-style)
    - Gradient descent (if using autodiff framework)
    - Online learning (recursive least squares)
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        bias: bool = True,
        initialization: str = "zeros",
    ):
        """
        Initialize the readout head.
        
        Args:
            input_dim: Dimension of input state vector
            output_dim: Dimension of output predictions
            bias: Whether to include bias term
            initialization: Weight initialization ('zeros', 'random', 'xavier')
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.bias = bias
        
        # Initialize weights
        if initialization == "zeros":
            self.W = np.zeros((input_dim, output_dim))
        elif initialization == "random":
            self.W = np.random.normal(0, 0.01, (input_dim, output_dim))
        elif initialization == "xavier":
            scale = np.sqrt(2.0 / (input_dim + output_dim))
            self.W = np.random.normal(0, scale, (input_dim, output_dim))
        else:
            raise ValueError(f"Unknown initialization: {initialization}")
        
        # Initialize bias
        if bias:
            self.b = np.zeros(output_dim)
        else:
            self.b = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through the readout head.
        
        Args:
            x: Input state vector, shape (input_dim,) or (batch_size, input_dim)
            
        Returns:
            Output predictions, shape (output_dim,) or (batch_size, output_dim)
        """
        if x.ndim == 1:
            # Single sample
            output = x @ self.W
            if self.bias:
                output += self.b
            return output
        else:
            # Batch of samples
            output = x @ self.W
            if self.bias:
                output += self.b[None, :]
            return output
    
    def set_weights(self, W: np.ndarray, b: Optional[np.ndarray] = None):
        """
        Set the weights and bias of the readout head.
        
        Args:
            W: Weight matrix, shape (input_dim, output_dim)
            b: Bias vector, shape (output_dim,) or None
        """
        assert W.shape == (self.input_dim, self.output_dim)
        self.W = W.copy()
        
        if b is not None:
            assert b.shape == (self.output_dim,)
            self.b = b.copy()
        elif self.bias:
            self.b = np.zeros(self.output_dim)
    
    def get_weights(self) -> tuple:
        """
        Get the current weights and bias.
        
        Returns:
            Tuple of (W, b) where W is weight matrix and b is bias vector
        """
        return self.W.copy(), self.b.copy() if self.bias else None
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Make the readout head callable."""
        return self.forward(x)
    
    def __repr__(self):
        return (f"ReadoutHead(input_dim={self.input_dim}, "
                f"output_dim={self.output_dim}, bias={self.bias})")
