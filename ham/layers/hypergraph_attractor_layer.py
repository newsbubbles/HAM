"""
Core Hypergraph Attractor Layer implementation.

This is the main building block of HAM - a layer of n-dimensional oscillators
connected by a hypergraph structure that learns attractor fields for prediction.
"""

import numpy as np
from typing import Optional, Union
from ..core.base import BaseAttractorLayer
from ..core.utils import spectral_normalize, generate_random_graph, normalize_adjacency


class HypergraphAttractorLayer(BaseAttractorLayer):
    """
    A hypergraph of n-dimensional oscillators with learned attractor dynamics.
    
    This layer implements the core HAM architecture:
    - Nodes are n-dimensional oscillators with internal state
    - Edges define coupling between oscillators  
    - Dynamics evolve toward learned attractor fields
    - No traditional backpropagation through recurrent connections
    
    The update rule is:
    X(t+1) = (1-α)X(t) + α*φ(X(t)W_self + X_nbr(t)W_nbr + u(t)B + b)
    
    Where:
    - X(t): Node states at time t, shape (num_nodes, state_dim)
    - X_nbr(t): Neighbor-aggregated states
    - u(t): External input
    - α: Leak rate controlling dynamics speed
    - φ: Nonlinear activation (tanh)
    """
    
    def __init__(
        self,
        num_nodes: int,
        state_dim: int,
        input_dim: int,
        leak: float = 0.3,
        spectral_radius: float = 0.9,
        connectivity: float = 0.1,
        adjacency_matrix: Optional[np.ndarray] = None,
        normalization: str = "degree",
        activation: str = "tanh",
        seed: Optional[int] = None,
    ):
        """
        Initialize the Hypergraph Attractor Layer.
        
        Args:
            num_nodes: Number of oscillator nodes
            state_dim: Dimensionality of each node's internal state
            input_dim: Dimensionality of external input
            leak: Leak rate α ∈ (0,1] controlling dynamics speed
            spectral_radius: Target spectral radius for stability
            connectivity: Edge probability for random graph (if adjacency_matrix is None)
            adjacency_matrix: Custom adjacency matrix (if None, generates random)
            normalization: Adjacency normalization method ('degree', 'symmetric', 'none')
            activation: Activation function ('tanh', 'sigmoid', 'relu')
            seed: Random seed for reproducibility
        """
        super().__init__(num_nodes, state_dim, input_dim)
        
        if seed is not None:
            np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        
        self.leak = leak
        self.spectral_radius = spectral_radius
        self.connectivity = connectivity
        self.normalization = normalization
        
        # Set activation function
        if activation == "tanh":
            self.activation = np.tanh
        elif activation == "sigmoid":
            self.activation = lambda x: 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        elif activation == "relu":
            self.activation = lambda x: np.maximum(0, x)
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Generate or use provided adjacency matrix
        if adjacency_matrix is None:
            self.A = generate_random_graph(num_nodes, connectivity, directed=True, self_loops=False)
        else:
            assert adjacency_matrix.shape == (num_nodes, num_nodes)
            self.A = adjacency_matrix.copy()
        
        # Normalize adjacency matrix
        self.A_norm = normalize_adjacency(self.A, method=normalization)
        
        # Initialize weight matrices
        self._initialize_weights()
        
        # Initialize state
        self.reset_state()
    
    def _initialize_weights(self):
        """Initialize the weight matrices with spectral radius control."""
        # Recurrent weight matrices
        W_self = self.rng.normal(scale=1.0, size=(self.state_dim, self.state_dim))
        W_nbr = self.rng.normal(scale=1.0, size=(self.state_dim, self.state_dim))
        
        # Scale to desired spectral radius for stability
        # We approximate the spectral radius of the combined recurrent system
        W_combined = np.block([[W_self, W_nbr]])
        W_combined = spectral_normalize(W_combined, self.spectral_radius)
        
        self.W_self = W_combined[:, :self.state_dim]
        self.W_nbr = W_combined[:, self.state_dim:]
        
        # Input coupling matrix
        self.B = self.rng.normal(scale=0.1, size=(self.input_dim, self.state_dim))
        
        # Bias vector
        self.b = np.zeros((self.state_dim,))
    
    def reset_state(self, batch_size: int = 1):
        """
        Reset the internal state of all oscillators.
        
        Args:
            batch_size: Number of parallel sequences (for future batching support)
        """
        self.X = np.zeros((self.num_nodes, self.state_dim))
    
    def step(self, u_t: np.ndarray) -> np.ndarray:
        """
        Advance the dynamical system by one time step.
        
        Args:
            u_t: Input vector at time t, shape (input_dim,)
            
        Returns:
            Updated state X(t+1), shape (num_nodes, state_dim)
        """
        assert u_t.shape == (self.input_dim,), f"Expected input shape {(self.input_dim,)}, got {u_t.shape}"
        
        # Neighbor aggregation via normalized adjacency
        X_nbr = self.A_norm @ self.X  # (num_nodes, state_dim)
        
        # Pre-activation: combine self, neighbor, and input signals
        Z = (self.X @ self.W_self +           # Self dynamics
             X_nbr @ self.W_nbr +             # Neighbor coupling
             u_t @ self.B +                   # External input (broadcast)
             self.b)                          # Bias
        
        # Apply nonlinearity
        Phi = self.activation(Z)
        
        # Leaky integration update
        self.X = (1.0 - self.leak) * self.X + self.leak * Phi
        
        return self.X
    
    def get_state_vector(self) -> np.ndarray:
        """
        Get the flattened state vector for readout.
        
        Returns:
            Flattened state vector, shape (num_nodes * state_dim,)
        """
        return self.X.reshape(-1)
    
    def get_adjacency_matrix(self) -> np.ndarray:
        """Get the (normalized) adjacency matrix."""
        return self.A_norm.copy()
    
    def get_weights(self) -> dict:
        """Get all weight matrices as a dictionary."""
        return {
            'W_self': self.W_self.copy(),
            'W_nbr': self.W_nbr.copy(), 
            'B': self.B.copy(),
            'b': self.b.copy()
        }
    
    def set_weights(self, weights: dict):
        """Set weight matrices from a dictionary."""
        if 'W_self' in weights:
            self.W_self = weights['W_self'].copy()
        if 'W_nbr' in weights:
            self.W_nbr = weights['W_nbr'].copy()
        if 'B' in weights:
            self.B = weights['B'].copy()
        if 'b' in weights:
            self.b = weights['b'].copy()
    
    def __repr__(self):
        return (f"HypergraphAttractorLayer(nodes={self.num_nodes}, "
                f"state_dim={self.state_dim}, input_dim={self.input_dim}, "
                f"leak={self.leak}, spectral_radius={self.spectral_radius})")
