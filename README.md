# HAM - Hypergraph Attractor Machine

A neural network architecture based on dynamical systems theory, using structured hypergraphs of n-dimensional oscillators with learned attractor fields for predictive tasks.

## Overview

HAM (Hypergraph Attractor Machine) represents a novel approach to neural computation that draws inspiration from dynamical systems theory, reservoir computing, and attractor networks. Instead of traditional backpropagation, HAM uses:

- **Hypergraph structure**: Nodes are n-dimensional oscillators connected via hypergraph topology
- **Attractor dynamics**: Memory is stored as attractor shapes, prediction = trajectory convergence  
- **No backward pass**: Uses reservoir computing principles with learned readouts
- **Continuous computation**: Physics-native computation using differential equations

## Key Features

✅ **Attractor-based computation** - Information processing through dynamical attractors  
✅ **Hypergraph connectivity** - Complex multi-way relationships between oscillators  
✅ **Fast training** - Ridge regression for readout weights, no backprop through dynamics  
✅ **Modular architecture** - Stack layers, customize connectivity, multiple readout heads  
✅ **Stable dynamics** - Spectral radius control for guaranteed stability  
✅ **Multiple tasks** - Time series prediction, sequence classification, pattern recognition  

## Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd HAM

# Install dependencies
pip install numpy matplotlib
```

### Basic Usage

```python
from ham.layers.hypergraph_attractor_layer import HypergraphAttractorLayer
from ham.layers.readout_head import ReadoutHead
from ham.training.reservoir_trainer import ReservoirTrainer

# Create a HAM layer
layer = HypergraphAttractorLayer(
    num_nodes=50,      # Number of oscillator nodes
    state_dim=5,       # Dimensionality of each oscillator
    input_dim=1,       # Input dimension
    leak=0.3,          # Leak rate for dynamics
    spectral_radius=0.9,  # Stability parameter
    connectivity=0.1,  # Graph connectivity
)

# Create readout head
readout = ReadoutHead(
    input_dim=layer.output_dim,
    output_dim=1,
    bias=True,
)

# Train using reservoir approach
trainer = ReservoirTrainer(washout=50, ridge_lambda=1e-4)
W_out, b_out = trainer.train_readout(layer, inputs, targets)
readout.set_weights(W_out, b_out)

# Make predictions
layer.reset_state()
for u_t in test_inputs:
    layer.step(u_t)
    state = layer.get_state_vector()
    prediction = readout.forward(state)
```

### Run the Demo

```bash
# Run complete demo with examples
python demo.py

# Run basic tests
python tests/test_basic.py
```

## Examples

### 1. Sine Wave Prediction

Classic time series prediction task demonstrating core HAM functionality:

```python
from ham.examples.sine_wave_prediction import SineWavePredictionExample

example = SineWavePredictionExample(num_nodes=50, state_dim=5)
results = example.run_full_example(T=5000, plot=True)
print(f"MSE: {results['metrics']['mse']:.6f}")
```

### 2. Sequence Classification

Discrete sequence pattern recognition:

```python
from ham.examples.sequence_classification import SequenceClassificationExample

example = SequenceClassificationExample(num_nodes=100, state_dim=8)
results = example.run_full_example(num_train=1000, seq_length=20)
print(f"Accuracy: {results['evaluation']['accuracy']:.3f}")
```

## Architecture

### Core Components

1. **HypergraphAttractorLayer**: The main building block
   - N-dimensional oscillators as nodes
   - Hypergraph connectivity between nodes
   - Leaky integration dynamics: `X(t+1) = (1-α)X(t) + α*φ(Z(t))`
   - Spectral radius control for stability

2. **ReadoutHead**: Linear transformation from state to predictions
   - Ridge regression training
   - Optional bias terms
   - Multiple output dimensions

3. **AttractorStack**: Multiple layers for hierarchical dynamics
   - Feedforward or feedback connections
   - Different timescales per layer
   - Skip connections

4. **Training**: Reservoir computing approach
   - Fixed dynamics, learned readout
   - Ridge regression (closed-form solution)
   - Online learning support

### Mathematical Foundation

The core update rule for each attractor layer:

```
X(t+1) = (1-α)X(t) + α*tanh(X(t)W_self + X_nbr(t)W_nbr + u(t)B + b)
```

Where:
- `X(t)`: Node states at time t, shape `(num_nodes, state_dim)`
- `X_nbr(t)`: Neighbor-aggregated states via adjacency matrix
- `u(t)`: External input
- `α`: Leak rate controlling dynamics speed
- `W_self, W_nbr`: Learned recurrent weight matrices
- `B`: Input coupling matrix
- `b`: Bias vector

## Project Structure

```
HAM/
├── ham/                    # Main package
│   ├── core/               # Base classes and utilities
│   │   ├── base.py         # Abstract base classes
│   │   └── utils.py        # Utility functions
│   ├── layers/             # Layer implementations
│   │   ├── hypergraph_attractor_layer.py
│   │   ├── attractor_stack.py
│   │   └── readout_head.py
│   ├── training/           # Training algorithms
│   │   ├── reservoir_trainer.py
│   │   └── gradient_trainer.py
│   └── examples/           # Example applications
│       ├── sine_wave_prediction.py
│       └── sequence_classification.py
├── tests/                  # Test suite
├── notes/                  # Research notes and documentation
│   └── seed.md             # Original research document
├── demo.py                 # Main demonstration script
└── README.md              # This file
```

## Research Background

HAM builds on several research areas:

- **Reservoir Computing**: Fixed random dynamics + learned readout
- **Continuous Attractor Networks**: Spatial/temporal memory in neural manifolds
- **Neural Cellular Automata**: Self-organizing computational substrates
- **Free Energy Principle**: Predictive processing and active inference
- **Synergetics**: Order parameters and self-organization
- **Dynamical Systems Theory**: Attractor dynamics and stability

See `notes/seed.md` for the complete theoretical foundation and literature review.

## Performance Characteristics

### Advantages
- **Fast training**: No backprop through recurrent connections
- **Stable dynamics**: Guaranteed convergence with spectral radius control
- **Memory efficiency**: Distributed state representation
- **Parallelizable**: Matrix operations, suitable for GPU acceleration
- **Interpretable**: Attractor basins correspond to learned patterns

### Current Limitations
- **Scaling unknown**: No established scaling laws like transformers
- **Limited evaluation**: Needs comparison on standard benchmarks
- **Theory gaps**: Connection to universal approximation unclear
- **Implementation**: NumPy prototype, needs production framework

## Future Directions

1. **Scale to larger problems**: Language modeling, computer vision
2. **GPU acceleration**: JAX/PyTorch implementation with autodiff
3. **Architecture search**: Optimal hypergraph topologies
4. **Theoretical analysis**: Memory capacity, approximation theory
5. **Hybrid approaches**: Combine with attention mechanisms
6. **Biological plausibility**: Connection to cortical dynamics

## Contributing

This is an experimental research project. Contributions welcome:

- Performance benchmarks on standard datasets
- Alternative training algorithms (local learning, evolutionary)
- Scaling analysis and theoretical insights
- GPU/JAX implementation
- Novel applications and use cases

## Citation

If you use HAM in your research, please cite:

```
@misc{ham2024,
  title={HAM: Hypergraph Attractor Machine},
  author={HAM Research Team},
  year={2024},
  note={Experimental neural architecture based on attractor dynamics}
}
```

## License

MIT License - see LICENSE file for details.

---

*HAM represents a novel direction in neural computation, bridging dynamical systems theory with practical machine learning. While experimental, it demonstrates the potential for physics-inspired architectures beyond traditional gradient-based approaches.*
