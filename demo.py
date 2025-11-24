#!/usr/bin/env python3
"""
HAM (Hypergraph Attractor Machine) Demo

This script demonstrates the basic functionality of HAM networks
with sine wave prediction, sequence classification, and text prediction examples.
"""

import numpy as np
import sys
import os

# Add ham package to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ham.examples.sine_wave_prediction import SineWavePredictionExample
from ham.examples.sequence_classification import SequenceClassificationExample
from ham.examples.text_prediction import TextPredictionExample, create_sample_corpus


def demo_sine_wave():
    """Demonstrate HAM on sine wave prediction."""
    print("\n" + "=" * 60)
    print("DEMO 1: Sine Wave Prediction")
    print("=" * 60)
    
    # Create and run the sine wave example
    example = SineWavePredictionExample(
        num_nodes=50,
        state_dim=5,
        leak=0.3,
        spectral_radius=0.9,
        connectivity=0.1,
        seed=42,
    )
    
    # Run the full example (generates data, trains, evaluates)
    results = example.run_full_example(T=2000, plot=False)  # Set plot=True to see graphs
    
    print(f"\nFinal Results:")
    print(f"  MSE: {results['metrics']['mse']:.6f}")
    print(f"  MAE: {results['metrics']['mae']:.6f}")
    print(f"  R²:  {results['metrics']['r2']:.6f}")
    
    return results


def demo_sequence_classification():
    """Demonstrate HAM on sequence classification."""
    print("\n" + "=" * 60)
    print("DEMO 2: Sequence Classification")
    print("=" * 60)
    
    # Create and run the sequence classification example
    example = SequenceClassificationExample(
        num_nodes=100,
        state_dim=8,
        leak=0.2,
        spectral_radius=0.95,
        connectivity=0.05,
        seed=42,
    )
    
    # Run with smaller dataset for demo
    results = example.run_full_example(
        num_train=500,
        num_test=100,
        seq_length=15,
    )
    
    print(f"\nFinal Results:")
    print(f"  Accuracy: {results['evaluation']['accuracy']:.3f}")
    print(f"  Per-class Accuracy: {results['evaluation']['per_class_accuracy']}")
    
    return results


def demo_text_prediction():
    """Demonstrate HAM on text prediction/language modeling."""
    print("\n" + "=" * 60)
    print("DEMO 3: Text Prediction")
    print("=" * 60)
    
    # Create sample corpus
    texts = create_sample_corpus()
    print(f"Sample corpus: {len(texts)} sentences")
    print("Examples:")
    for i, text in enumerate(texts[:3]):
        print(f"  {i+1}. {text}")
    
    # Create and run the text prediction example
    example = TextPredictionExample(
        vocab_size=200,
        embed_dim=24,
        num_nodes=30,
        state_dim=4,
        seed=42,
    )
    
    # Run the full example
    results = example.run_full_example(texts)
    
    print(f"\nFinal Results:")
    print(f"  Perplexity: {results['perplexity']:.2f}")
    print(f"  Vocabulary size: {results['config']['vocab_size']}")
    print(f"  Training sequences: {results['training']['num_sequences']}")
    
    return results


def demo_architecture_overview():
    """Show the architecture components."""
    print("\n" + "=" * 60)
    print("DEMO 4: Architecture Overview")
    print("=" * 60)
    
    from ham.layers.hypergraph_attractor_layer import HypergraphAttractorLayer
    from ham.layers.readout_head import ReadoutHead
    from ham.layers.attractor_stack import AttractorStack
    from ham.training.reservoir_trainer import ReservoirTrainer
    
    print("HAM Architecture Components:")
    print()
    
    # Single layer
    print("1. Hypergraph Attractor Layer:")
    layer = HypergraphAttractorLayer(
        num_nodes=30,
        state_dim=4,
        input_dim=2,
        leak=0.3,
        spectral_radius=0.9,
        connectivity=0.1,
    )
    print(f"   {layer}")
    print(f"   Output dimension: {layer.output_dim}")
    print()
    
    # Readout head
    print("2. Readout Head:")
    readout = ReadoutHead(
        input_dim=layer.output_dim,
        output_dim=3,
        bias=True,
    )
    print(f"   {readout}")
    print()
    
    # Stack of layers
    print("3. Attractor Stack:")
    layer2 = HypergraphAttractorLayer(
        num_nodes=20,
        state_dim=6,
        input_dim=layer.output_dim,  # Takes output from first layer
        leak=0.2,
        spectral_radius=0.85,
        connectivity=0.15,
    )
    
    stack = AttractorStack(
        layers=[layer, layer2],
        connection_pattern="feedforward",
    )
    print(f"   {stack}")
    print(f"   Total output dimension: {stack.output_dim}")
    print()
    
    # Trainer
    print("4. Reservoir Trainer:")
    trainer = ReservoirTrainer(
        washout=50,
        ridge_lambda=1e-4,
    )
    print(f"   Washout: {trainer.washout} steps")
    print(f"   Ridge regularization: {trainer.ridge_lambda}")
    print()
    
    # Demonstrate dynamics
    print("5. Dynamics Example:")
    layer.reset_state()
    print(f"   Initial state norm: {np.linalg.norm(layer.get_state_vector()):.4f}")
    
    for i in range(5):
        u_t = np.random.randn(2)
        layer.step(u_t)
        state_norm = np.linalg.norm(layer.get_state_vector())
        print(f"   Step {i+1} state norm: {state_norm:.4f}")
    
    print("\n   ✓ Architecture components working correctly")


def main():
    """Run all demos."""
    print("HAM (Hypergraph Attractor Machine) Demo")
    print("Based on dynamical systems theory and attractor dynamics")
    print("Original concept from research on attractor-based neural networks")
    
    try:
        # Demo 1: Sine wave prediction (core example)
        sine_results = demo_sine_wave()
        
        # Demo 2: Sequence classification
        seq_results = demo_sequence_classification()
        
        # Demo 3: Text prediction (new!)
        text_results = demo_text_prediction()
        
        # Demo 4: Architecture overview
        demo_architecture_overview()
        
        print("\n" + "=" * 60)
        print("ALL DEMOS COMPLETED SUCCESSFULLY! ✓")
        print("=" * 60)
        
        print("\nSummary:")
        print(f"  Sine Wave Prediction MSE: {sine_results['metrics']['mse']:.6f}")
        print(f"  Sequence Classification Accuracy: {seq_results['evaluation']['accuracy']:.3f}")
        print(f"  Text Prediction Perplexity: {text_results['perplexity']:.2f}")
        print("\nHAM demonstrates:")
        print("  • Attractor-based computation without traditional backpropagation")
        print("  • Reservoir computing with learned attractor fields")
        print("  • Hypergraph connectivity for complex dynamics")
        print("  • Fast training via ridge regression")
        print("  • Modular architecture for different tasks")
        print("  • Language modeling with discrete token prediction")
        
        return {
            'sine_wave': sine_results,
            'sequence_classification': seq_results,
            'text_prediction': text_results,
        }
        
    except ImportError as e:
        print(f"\nError: Missing dependency - {e}")
        print("Make sure numpy is installed: pip install numpy")
        if "matplotlib" in str(e):
            print("For plotting, install: pip install matplotlib")
        return None
    
    except Exception as e:
        print(f"\nError during demo: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()
