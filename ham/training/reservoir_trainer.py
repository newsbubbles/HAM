"""
Reservoir-style training for HAM networks.

This implements the training approach from the original prototype:
- Fixed attractor dynamics (no backprop through recurrent connections)
- Linear readout trained via ridge regression
- Fast, closed-form solution
"""

import numpy as np
from typing import Union, Tuple, Optional
from ..core.base import BaseAttractorLayer
from ..layers.attractor_stack import AttractorStack
from ..layers.readout_head import ReadoutHead


class ReservoirTrainer:
    """
    Reservoir-style trainer for HAM networks.
    
    This trainer treats the attractor layers as a fixed dynamical system
    (like a reservoir computer) and only trains the linear readout weights
    using ridge regression. This is fast and doesn't require backpropagation
    through the recurrent dynamics.
    """
    
    def __init__(
        self,
        washout: int = 50,
        ridge_lambda: float = 1e-4,
        online_learning: bool = False,
        forgetting_factor: float = 0.99,
    ):
        """
        Initialize the reservoir trainer.
        
        Args:
            washout: Number of initial time steps to ignore (let dynamics settle)
            ridge_lambda: Ridge regression regularization parameter
            online_learning: Whether to use online (recursive) learning
            forgetting_factor: Forgetting factor for online learning (0 < f <= 1)
        """
        self.washout = washout
        self.ridge_lambda = ridge_lambda
        self.online_learning = online_learning
        self.forgetting_factor = forgetting_factor
        
        # For online learning
        self.P = None  # Inverse correlation matrix
        self.initialized = False
    
    def train_readout(
        self,
        layer: Union[BaseAttractorLayer, AttractorStack],
        inputs: np.ndarray,
        targets: np.ndarray,
        readout_head: Optional[ReadoutHead] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Train the readout weights using ridge regression.
        
        Args:
            layer: Attractor layer or stack to train on
            inputs: Input sequences, shape (T, input_dim)
            targets: Target outputs, shape (T, output_dim)
            readout_head: Optional readout head to train (if None, returns raw weights)
            
        Returns:
            Tuple of (W_out, b_out) - weight matrix and bias vector
        """
        T, input_dim = inputs.shape
        T2, output_dim = targets.shape
        assert T == T2, f"Input length {T} != target length {T2}"
        
        # Reset layer state
        layer.reset_state()
        
        # Collect states after washout period
        states = []
        effective_targets = []
        
        print(f"Collecting states over {T} time steps (washout: {self.washout})...")
        
        for t in range(T):
            # Step the layer forward
            u_t = inputs[t]
            layer.step(u_t)
            
            # Collect state after washout
            if t >= self.washout:
                state_vec = layer.get_state_vector()
                states.append(state_vec)
                effective_targets.append(targets[t])
        
        if len(states) == 0:
            raise ValueError(f"No states collected after washout {self.washout}")
        
        # Stack collected states and targets
        X_mat = np.stack(states, axis=0)  # (T_eff, state_dim)
        Y_mat = np.stack(effective_targets, axis=0)  # (T_eff, output_dim)
        
        print(f"Training on {X_mat.shape[0]} samples, "
              f"state dim: {X_mat.shape[1]}, output dim: {Y_mat.shape[1]}")
        
        if self.online_learning:
            # Online learning (recursive least squares)
            W_out, b_out = self._train_online(X_mat, Y_mat)
        else:
            # Batch ridge regression
            W_out, b_out = self._train_batch(X_mat, Y_mat)
        
        # Set weights in readout head if provided
        if readout_head is not None:
            readout_head.set_weights(W_out, b_out)
        
        return W_out, b_out
    
    def _train_batch(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Batch ridge regression training.
        
        Args:
            X: State matrix, shape (T, state_dim)
            Y: Target matrix, shape (T, output_dim)
            
        Returns:
            Tuple of (W_out, b_out)
        """
        # Add bias column to state matrix
        X_aug = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
        
        # Ridge regression: (X^T X + λI)^{-1} X^T Y
        state_dim_plus_1 = X_aug.shape[1]
        I = np.eye(state_dim_plus_1)
        I[-1, -1] = 0.0  # Don't penalize bias
        
        XtX = X_aug.T @ X_aug
        XtY = X_aug.T @ Y
        
        # Solve the normal equations
        try:
            W_aug = np.linalg.solve(XtX + self.ridge_lambda * I, XtY)
        except np.linalg.LinAlgError:
            print("Warning: Singular matrix, using pseudoinverse")
            W_aug = np.linalg.pinv(XtX + self.ridge_lambda * I) @ XtY
        
        # Split into weights and bias
        W_out = W_aug[:-1, :]  # (state_dim, output_dim)
        b_out = W_aug[-1, :]   # (output_dim,)
        
        return W_out, b_out
    
    def _train_online(self, X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Online learning using recursive least squares.
        
        Args:
            X: State matrix, shape (T, state_dim)
            Y: Target matrix, shape (T, output_dim)
            
        Returns:
            Tuple of (W_out, b_out)
        """
        T, state_dim = X.shape
        output_dim = Y.shape[1]
        
        # Initialize if first time
        if not self.initialized:
            self.P = np.eye(state_dim + 1) / self.ridge_lambda  # Inverse correlation matrix
            self.W_aug = np.zeros((state_dim + 1, output_dim))  # Augmented weights
            self.initialized = True
        
        # Online updates
        for t in range(T):
            x_t = np.concatenate([X[t], [1.0]])  # Add bias
            y_t = Y[t]
            
            # Recursive least squares update
            k = self.P @ x_t / (self.forgetting_factor + x_t.T @ self.P @ x_t)
            self.P = (self.P - np.outer(k, x_t.T @ self.P)) / self.forgetting_factor
            
            # Weight update
            error = y_t - x_t.T @ self.W_aug
            self.W_aug += np.outer(k, error)
        
        # Split into weights and bias
        W_out = self.W_aug[:-1, :]
        b_out = self.W_aug[-1, :]
        
        return W_out, b_out
    
    def evaluate(
        self,
        layer: Union[BaseAttractorLayer, AttractorStack],
        inputs: np.ndarray,
        targets: np.ndarray,
        W_out: np.ndarray,
        b_out: np.ndarray,
    ) -> dict:
        """
        Evaluate trained model on test data.
        
        Args:
            layer: Trained attractor layer
            inputs: Test input sequences
            targets: Test target outputs
            W_out: Trained output weights
            b_out: Trained output bias
            
        Returns:
            Dictionary of evaluation metrics
        """
        layer.reset_state()
        
        predictions = []
        T = len(inputs)
        
        for t in range(T):
            layer.step(inputs[t])
            state_vec = layer.get_state_vector()
            pred = state_vec @ W_out + b_out
            predictions.append(pred)
        
        predictions = np.array(predictions)
        
        # Compute metrics
        mse = np.mean((predictions - targets) ** 2)
        mae = np.mean(np.abs(predictions - targets))
        
        # R-squared (coefficient of determination)
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'predictions': predictions,
        }
