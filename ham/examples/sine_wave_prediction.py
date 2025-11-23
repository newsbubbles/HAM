"""
Sine wave prediction example from the original prototype.

This demonstrates the basic HAM architecture on a simple time series
prediction task: predicting the next value of a noisy sine wave.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple

from ..layers.hypergraph_attractor_layer import HypergraphAttractorLayer
from ..layers.readout_head import ReadoutHead
from ..training.reservoir_trainer import ReservoirTrainer


class SineWavePredictionExample:
    """
    Example demonstrating HAM on sine wave prediction.
    
    This recreates the toy example from the original prototype:
    - Generate a noisy sine wave
    - Train HAM to predict next step
    - Evaluate prediction quality
    """
    
    def __init__(
        self,
        num_nodes: int = 50,
        state_dim: int = 5,
        leak: float = 0.3,
        spectral_radius: float = 0.9,
        connectivity: float = 0.1,
        seed: Optional[int] = 42,
    ):
        """
        Initialize the sine wave prediction example.
        
        Args:
            num_nodes: Number of oscillator nodes
            state_dim: State dimension per node
            leak: Leak rate for dynamics
            spectral_radius: Spectral radius for stability
            connectivity: Graph connectivity
            seed: Random seed for reproducibility
        """
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.leak = leak
        self.spectral_radius = spectral_radius
        self.connectivity = connectivity
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize layer and trainer
        self.layer = HypergraphAttractorLayer(
            num_nodes=num_nodes,
            state_dim=state_dim,
            input_dim=1,  # Scalar input (sine wave value)
            leak=leak,
            spectral_radius=spectral_radius,
            connectivity=connectivity,
            seed=seed,
        )
        
        self.readout = ReadoutHead(
            input_dim=self.layer.output_dim,
            output_dim=1,  # Scalar output (next sine wave value)
            bias=True,
        )
        
        self.trainer = ReservoirTrainer(
            washout=100,
            ridge_lambda=1e-4,
        )
        
        # Store training data and results
        self.signal = None
        self.inputs = None
        self.targets = None
        self.predictions = None
        self.metrics = None
    
    def generate_data(
        self,
        T: int = 5000,
        frequency: float = 1.0,
        noise_level: float = 0.1,
        phase: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate noisy sine wave data.
        
        Args:
            T: Number of time steps
            frequency: Frequency of sine wave (in cycles per 2π time units)
            noise_level: Standard deviation of additive noise
            phase: Phase offset
            
        Returns:
            Tuple of (signal, inputs, targets)
        """
        # Generate time points
        t = np.linspace(0, 50 * np.pi, T)
        
        # Generate clean sine wave
        clean_signal = np.sin(frequency * t + phase)
        
        # Add noise
        noise = np.random.normal(0, noise_level, T)
        self.signal = clean_signal + noise
        
        # Create input-target pairs
        self.inputs = self.signal.reshape(-1, 1)  # (T, 1)
        self.targets = np.roll(self.signal, -1).reshape(-1, 1)  # Next step prediction
        self.targets[-1] = 0.0  # Dummy value for last target
        
        print(f"Generated sine wave data: T={T}, frequency={frequency}, noise={noise_level}")
        
        return self.signal, self.inputs, self.targets
    
    def train(self) -> dict:
        """
        Train the HAM network on the sine wave data.
        
        Returns:
            Training metrics
        """
        if self.inputs is None or self.targets is None:
            raise ValueError("Must generate data first using generate_data()")
        
        print("Training HAM on sine wave prediction...")
        
        # Train the readout
        W_out, b_out = self.trainer.train_readout(
            layer=self.layer,
            inputs=self.inputs,
            targets=self.targets,
            readout_head=self.readout,
        )
        
        print(f"Trained readout weights: {W_out.shape}, bias: {b_out.shape}")
        
        return {'W_out': W_out, 'b_out': b_out}
    
    def evaluate(self, plot: bool = True) -> dict:
        """
        Evaluate the trained model.
        
        Args:
            plot: Whether to plot results
            
        Returns:
            Evaluation metrics
        """
        if self.inputs is None or self.targets is None:
            raise ValueError("Must generate data and train first")
        
        print("Evaluating trained model...")
        
        # Get predictions
        self.layer.reset_state()
        predictions = []
        
        T = len(self.inputs)
        for t in range(T):
            self.layer.step(self.inputs[t])
            state_vec = self.layer.get_state_vector()
            pred = self.readout.forward(state_vec)
            predictions.append(pred[0])  # Extract scalar
        
        self.predictions = np.array(predictions)
        
        # Compute metrics (excluding last dummy target)
        valid_indices = slice(None, -1)
        mse = np.mean((self.predictions[valid_indices] - self.targets[valid_indices, 0]) ** 2)
        mae = np.mean(np.abs(self.predictions[valid_indices] - self.targets[valid_indices, 0]))
        
        # R-squared
        ss_res = np.sum((self.targets[valid_indices, 0] - self.predictions[valid_indices]) ** 2)
        ss_tot = np.sum((self.targets[valid_indices, 0] - np.mean(self.targets[valid_indices, 0])) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        
        self.metrics = {
            'mse': mse,
            'mae': mae, 
            'r2': r2,
        }
        
        print(f"Evaluation metrics:")
        print(f"  MSE: {mse:.6f}")
        print(f"  MAE: {mae:.6f}")
        print(f"  R²:  {r2:.6f}")
        
        if plot:
            self.plot_results()
        
        return self.metrics
    
    def plot_results(self, time_range: Optional[Tuple[int, int]] = None):
        """
        Plot the results of sine wave prediction.
        
        Args:
            time_range: (start, end) indices to plot (if None, plots all)
        """
        if self.signal is None or self.predictions is None:
            raise ValueError("Must generate data and evaluate first")
        
        if time_range is None:
            start, end = 0, len(self.signal)
        else:
            start, end = time_range
        
        # Limit to reasonable range for plotting
        if end - start > 1000:
            end = start + 1000
            print(f"Limiting plot to {end - start} time steps for readability")
        
        plt.figure(figsize=(12, 8))
        
        # Plot signal and predictions
        plt.subplot(2, 1, 1)
        t_plot = np.arange(start, end)
        plt.plot(t_plot, self.signal[start:end], 'b-', alpha=0.7, label='True signal', linewidth=1)
        plt.plot(t_plot, self.predictions[start:end], 'r-', alpha=0.8, label='Predictions', linewidth=1)
        plt.xlabel('Time step')
        plt.ylabel('Value')
        plt.title('Sine Wave Prediction with HAM')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot prediction error
        plt.subplot(2, 1, 2)
        error = self.predictions[start:end] - self.signal[start:end]
        plt.plot(t_plot, error, 'g-', alpha=0.7, linewidth=1)
        plt.xlabel('Time step')
        plt.ylabel('Prediction error')
        plt.title('Prediction Error')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def run_full_example(self, T: int = 5000, plot: bool = True) -> dict:
        """
        Run the complete sine wave prediction example.
        
        Args:
            T: Number of time steps
            plot: Whether to plot results
            
        Returns:
            Complete results dictionary
        """
        print("=" * 60)
        print("HAM Sine Wave Prediction Example")
        print("=" * 60)
        
        # Generate data
        signal, inputs, targets = self.generate_data(T=T)
        
        # Train model
        train_results = self.train()
        
        # Evaluate model
        eval_results = self.evaluate(plot=plot)
        
        # Combine results
        results = {
            'signal': signal,
            'predictions': self.predictions,
            'metrics': eval_results,
            'training': train_results,
            'config': {
                'num_nodes': self.num_nodes,
                'state_dim': self.state_dim,
                'leak': self.leak,
                'spectral_radius': self.spectral_radius,
                'connectivity': self.connectivity,
            }
        }
        
        print("\nExample completed successfully!")
        return results


def main():
    """Run the sine wave prediction example."""
    example = SineWavePredictionExample(
        num_nodes=50,
        state_dim=5,
        leak=0.3,
        spectral_radius=0.9,
        connectivity=0.1,
        seed=42,
    )
    
    results = example.run_full_example(T=5000, plot=True)
    return results


if __name__ == "__main__":
    main()
