"""
Basic tests for HAM components.
"""

import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ham.layers.hypergraph_attractor_layer import HypergraphAttractorLayer
from ham.layers.readout_head import ReadoutHead
from ham.training.reservoir_trainer import ReservoirTrainer


def test_hypergraph_attractor_layer():
    """Test basic functionality of HypergraphAttractorLayer."""
    print("Testing HypergraphAttractorLayer...")
    
    # Create layer
    layer = HypergraphAttractorLayer(
        num_nodes=10,
        state_dim=3,
        input_dim=2,
        seed=42,
    )
    
    # Test initialization
    assert layer.num_nodes == 10
    assert layer.state_dim == 3
    assert layer.input_dim == 2
    assert layer.output_dim == 30  # 10 * 3
    
    # Test step function
    u_t = np.array([0.5, -0.3])
    state = layer.step(u_t)
    assert state.shape == (10, 3)
    
    # Test state vector
    state_vec = layer.get_state_vector()
    assert state_vec.shape == (30,)
    
    # Test multiple steps
    for _ in range(5):
        u_t = np.random.randn(2)
        layer.step(u_t)
    
    print("✓ HypergraphAttractorLayer tests passed")


def test_readout_head():
    """Test basic functionality of ReadoutHead."""
    print("Testing ReadoutHead...")
    
    # Create readout
    readout = ReadoutHead(
        input_dim=30,
        output_dim=5,
        bias=True,
    )
    
    # Test forward pass
    x = np.random.randn(30)
    output = readout.forward(x)
    assert output.shape == (5,)
    
    # Test batch forward pass
    x_batch = np.random.randn(10, 30)
    output_batch = readout.forward(x_batch)
    assert output_batch.shape == (10, 5)
    
    # Test weight setting
    W_new = np.random.randn(30, 5)
    b_new = np.random.randn(5)
    readout.set_weights(W_new, b_new)
    
    W_get, b_get = readout.get_weights()
    assert np.allclose(W_get, W_new)
    assert np.allclose(b_get, b_new)
    
    print("✓ ReadoutHead tests passed")


def test_reservoir_trainer():
    """Test basic functionality of ReservoirTrainer."""
    print("Testing ReservoirTrainer...")
    
    # Create components
    layer = HypergraphAttractorLayer(
        num_nodes=20,
        state_dim=4,
        input_dim=1,
        seed=42,
    )
    
    trainer = ReservoirTrainer(
        washout=10,
        ridge_lambda=1e-4,
    )
    
    # Generate simple test data
    T = 100
    inputs = np.random.randn(T, 1)
    targets = np.random.randn(T, 1)
    
    # Train
    W_out, b_out = trainer.train_readout(layer, inputs, targets)
    
    # Check output shapes
    assert W_out.shape == (layer.output_dim, 1)
    assert b_out.shape == (1,)
    
    print("✓ ReservoirTrainer tests passed")


def test_sine_wave_example():
    """Test the sine wave prediction example."""
    print("Testing sine wave example...")
    
    from ham.examples.sine_wave_prediction import SineWavePredictionExample
    
    # Create example with small parameters for fast testing
    example = SineWavePredictionExample(
        num_nodes=20,
        state_dim=3,
        seed=42,
    )
    
    # Generate small dataset
    signal, inputs, targets = example.generate_data(T=200)
    assert len(signal) == 200
    assert inputs.shape == (200, 1)
    assert targets.shape == (200, 1)
    
    # Train
    train_results = example.train()
    assert 'W_out' in train_results
    assert 'b_out' in train_results
    
    # Evaluate
    eval_results = example.evaluate(plot=False)
    assert 'mse' in eval_results
    assert 'mae' in eval_results
    assert 'r2' in eval_results
    
    print(f"  MSE: {eval_results['mse']:.4f}")
    print("✓ Sine wave example tests passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("Running HAM Basic Tests")
    print("=" * 50)
    
    test_hypergraph_attractor_layer()
    test_readout_head()
    test_reservoir_trainer()
    test_sine_wave_example()
    
    print("\n" + "=" * 50)
    print("All tests passed! ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tests()
