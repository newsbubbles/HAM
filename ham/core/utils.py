"""
Utility functions for HAM.
"""

import numpy as np
from typing import Tuple, Optional


def spectral_normalize(W: np.ndarray, target_radius: float = 0.9) -> np.ndarray:
    """
    Normalize a weight matrix to have a specific spectral radius.
    
    Args:
        W: Weight matrix to normalize
        target_radius: Desired spectral radius
        
    Returns:
        Normalized weight matrix
    """
    eigvals = np.linalg.eigvals(W)
    current_radius = np.max(np.abs(eigvals))
    
    if current_radius > 1e-6:
        scale = target_radius / current_radius
        return W * scale
    else:
        return W


def generate_random_graph(num_nodes: int, connectivity: float = 0.1, 
                         directed: bool = True, self_loops: bool = False) -> np.ndarray:
    """
    Generate a random graph adjacency matrix.
    
    Args:
        num_nodes: Number of nodes in the graph
        connectivity: Probability of edge between any two nodes
        directed: Whether the graph is directed
        self_loops: Whether to allow self-loops
        
    Returns:
        Adjacency matrix of shape (num_nodes, num_nodes)
    """
    rng = np.random.default_rng()
    A = (rng.random((num_nodes, num_nodes)) < connectivity).astype(float)
    
    if not self_loops:
        np.fill_diagonal(A, 0.0)
        
    if not directed:
        A = (A + A.T) / 2
        A = (A > 0.5).astype(float)
        
    return A


def generate_hypergraph(num_nodes: int, num_hyperedges: int, 
                       edge_size_range: Tuple[int, int] = (2, 5)) -> np.ndarray:
    """
    Generate a random hypergraph incidence matrix.
    
    Args:
        num_nodes: Number of nodes
        num_hyperedges: Number of hyperedges
        edge_size_range: (min_size, max_size) for hyperedge sizes
        
    Returns:
        Incidence matrix H of shape (num_nodes, num_hyperedges)
    """
    rng = np.random.default_rng()
    H = np.zeros((num_nodes, num_hyperedges))
    
    for e in range(num_hyperedges):
        edge_size = rng.integers(edge_size_range[0], edge_size_range[1] + 1)
        nodes_in_edge = rng.choice(num_nodes, size=edge_size, replace=False)
        H[nodes_in_edge, e] = 1.0
        
    return H


def normalize_adjacency(A: np.ndarray, method: str = "degree") -> np.ndarray:
    """
    Normalize an adjacency matrix.
    
    Args:
        A: Adjacency matrix
        method: Normalization method ('degree', 'symmetric', 'none')
        
    Returns:
        Normalized adjacency matrix
    """
    if method == "none":
        return A
    elif method == "degree":
        deg = A.sum(axis=1, keepdims=True) + 1e-6
        return A / deg
    elif method == "symmetric":
        deg = np.diag(A.sum(axis=1) + 1e-6)
        deg_sqrt_inv = np.diag(1.0 / np.sqrt(np.diag(deg)))
        return deg_sqrt_inv @ A @ deg_sqrt_inv
    else:
        raise ValueError(f"Unknown normalization method: {method}")
