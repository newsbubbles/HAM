"""
Stack of multiple attractor layers for hierarchical dynamics.
"""

import numpy as np
from typing import List, Optional, Union
from ..core.base import BaseAttractorLayer


class AttractorStack:
    """
    A stack of multiple attractor layers for hierarchical dynamics.
    
    This allows building deeper architectures where:
    - Each layer operates at potentially different timescales
    - Higher layers can influence lower layers (top-down)
    - Information flows both bottom-up and top-down
    
    The stack can be configured with different connection patterns:
    - feedforward: each layer only receives input from the layer below
    - feedback: bidirectional connections between adjacent layers
    - skip: layers can connect to non-adjacent layers
    """
    
    def __init__(
        self,
        layers: List[BaseAttractorLayer],
        connection_pattern: str = "feedforward",
        feedback_strength: float = 0.1,
    ):
        """
        Initialize the attractor stack.
        
        Args:
            layers: List of attractor layers from bottom to top
            connection_pattern: How layers are connected ('feedforward', 'feedback', 'skip')
            feedback_strength: Strength of top-down feedback connections
        """
        self.layers = layers
        self.connection_pattern = connection_pattern
        self.feedback_strength = feedback_strength
        self.num_layers = len(layers)
        
        # Validate layer compatibility
        self._validate_layers()
        
        # Initialize inter-layer connection weights if needed
        if connection_pattern in ["feedback", "skip"]:
            self._initialize_connections()
    
    def _validate_layers(self):
        """Ensure layers are compatible for stacking."""
        if self.num_layers < 2:
            raise ValueError("Stack must contain at least 2 layers")
        
        # For now, just check that each layer's output can feed into the next
        # In a more sophisticated version, we'd add explicit inter-layer mappings
        for i in range(self.num_layers - 1):
            layer = self.layers[i]
            next_layer = self.layers[i + 1]
            
            # This is a simplified check - in practice you might want
            # learnable projection layers between attractor layers
            if layer.output_dim != next_layer.input_dim:
                print(f"Warning: Layer {i} output dim ({layer.output_dim}) != "
                      f"Layer {i+1} input dim ({next_layer.input_dim})")
    
    def _initialize_connections(self):
        """Initialize inter-layer connection weights."""
        self.feedback_weights = []
        
        for i in range(self.num_layers - 1):
            # Feedback from layer i+1 to layer i
            upper_dim = self.layers[i + 1].output_dim
            lower_dim = self.layers[i].input_dim
            
            # Random feedback weights, scaled small
            W_feedback = np.random.normal(0, 0.01, (upper_dim, lower_dim))
            self.feedback_weights.append(W_feedback)
    
    def reset_state(self, batch_size: int = 1):
        """Reset state of all layers in the stack."""
        for layer in self.layers:
            layer.reset_state(batch_size)
    
    def step(self, u_t: np.ndarray) -> List[np.ndarray]:
        """
        Advance all layers by one time step.
        
        Args:
            u_t: Input to the bottom layer, shape (input_dim,)
            
        Returns:
            List of states from each layer
        """
        states = []
        current_input = u_t
        
        if self.connection_pattern == "feedforward":
            # Simple feedforward: each layer gets input from layer below
            for i, layer in enumerate(self.layers):
                if i == 0:
                    # Bottom layer gets external input
                    state = layer.step(current_input)
                else:
                    # Higher layers get state vector from layer below
                    prev_state_vec = self.layers[i-1].get_state_vector()
                    # Truncate or pad to match expected input dimension
                    if len(prev_state_vec) > layer.input_dim:
                        layer_input = prev_state_vec[:layer.input_dim]
                    elif len(prev_state_vec) < layer.input_dim:
                        layer_input = np.pad(prev_state_vec, 
                                           (0, layer.input_dim - len(prev_state_vec)))
                    else:
                        layer_input = prev_state_vec
                    state = layer.step(layer_input)
                
                states.append(state)
        
        elif self.connection_pattern == "feedback":
            # First do feedforward pass
            for i, layer in enumerate(self.layers):
                if i == 0:
                    state = layer.step(current_input)
                else:
                    prev_state_vec = self.layers[i-1].get_state_vector()
                    if len(prev_state_vec) > layer.input_dim:
                        layer_input = prev_state_vec[:layer.input_dim]
                    elif len(prev_state_vec) < layer.input_dim:
                        layer_input = np.pad(prev_state_vec,
                                           (0, layer.input_dim - len(prev_state_vec)))
                    else:
                        layer_input = prev_state_vec
                    state = layer.step(layer_input)
                states.append(state)
            
            # Then add feedback from higher layers (simplified)
            # In a full implementation, this would be more sophisticated
            for i in range(self.num_layers - 2, -1, -1):
                if i < len(self.feedback_weights):
                    upper_state = self.layers[i + 1].get_state_vector()
                    feedback = upper_state @ self.feedback_weights[i]
                    
                    # Apply feedback as a small perturbation
                    # This is a simplified approach - real feedback would be
                    # integrated into the layer dynamics
                    current_state = self.layers[i].get_state_vector()
                    if len(feedback) == len(current_state):
                        # This is a hack - in practice feedback should be properly
                        # integrated into the layer's step function
                        pass  # Would need to modify layer internals
        
        else:
            raise ValueError(f"Unknown connection pattern: {self.connection_pattern}")
        
        return states
    
    def get_state_vector(self) -> np.ndarray:
        """
        Get concatenated state vector from all layers.
        
        Returns:
            Concatenated state vectors from all layers
        """
        state_vecs = [layer.get_state_vector() for layer in self.layers]
        return np.concatenate(state_vecs)
    
    def get_layer_states(self) -> List[np.ndarray]:
        """
        Get individual state vectors from each layer.
        
        Returns:
            List of state vectors, one per layer
        """
        return [layer.get_state_vector() for layer in self.layers]
    
    @property
    def output_dim(self) -> int:
        """Total output dimension of concatenated state vectors."""
        return sum(layer.output_dim for layer in self.layers)
    
    def __repr__(self):
        layer_info = ", ".join([f"Layer{i}({type(layer).__name__})" 
                               for i, layer in enumerate(self.layers)])
        return f"AttractorStack({layer_info}, pattern={self.connection_pattern})"
