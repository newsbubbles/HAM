# HAM Meta-Optimization Implementation Plan

## Overview
Implement a meta-level hyperparameter optimization system specifically designed for HAM's unique parameter space and dynamics.

## Core Architecture

### HAMMetaOptimizer Class
```python
class HAMMetaOptimizer:
    def __init__(self, strategy='genetic', population_size=20, generations=50):
        self.strategy = strategy  # 'genetic', 'bayesian', 'progressive'
        self.population_size = population_size
        self.generations = generations
        self.task_suite = []  # Multiple evaluation tasks
        self.stability_threshold = 0.95
```

## Parameter Space Definition

### Core HAM Parameters
```python
HAM_PARAM_SPACE = {
    # Attractor Dynamics
    'spectral_radius': (0.5, 0.95),
    'leak_rate': (0.1, 0.8),
    'num_nodes': [10, 20, 30, 50, 100],
    'state_dim': [2, 4, 8, 16],
    
    # Hypergraph Structure
    'connectivity': (0.1, 0.9),
    'edge_weight_dist': ['uniform', 'gaussian', 'power_law'],
    'hyperedge_order': [2, 3, 4],  # 2=pairwise, 3=triplets, etc.
    
    # Training Dynamics
    'washout_steps': [10, 50, 100, 200],
    'ridge_alpha': (1e-6, 1e-1),
    'input_scaling': (0.1, 2.0),
    
    # Architecture
    'num_layers': [1, 2, 3],
    'layer_coupling': ['feedforward', 'bidirectional', 'skip']
}
```

## Three Optimization Strategies

### 1. Task-Adaptive Optimization
```python
class TaskAdaptiveOptimizer(HAMMetaOptimizer):
    def __init__(self):
        super().__init__(strategy='task_adaptive')
        self.task_signatures = {
            'time_series': {
                'spectral_radius': 0.95,
                'leak_rate': 0.3,
                'priority_params': ['spectral_radius', 'washout_steps']
            },
            'classification': {
                'spectral_radius': 0.8,
                'leak_rate': 0.5,
                'priority_params': ['num_nodes', 'ridge_alpha']
            },
            'language': {
                'spectral_radius': 0.9,
                'leak_rate': 0.4,
                'priority_params': ['state_dim', 'connectivity']
            }
        }
    
    def optimize_for_task(self, task_type, dataset):
        # Start with task-specific priors
        base_params = self.task_signatures[task_type]
        # Fine-tune priority parameters
        return self.fine_tune(base_params, dataset)
```

### 2. Progressive Architecture Search
```python
class ProgressiveOptimizer(HAMMetaOptimizer):
    def __init__(self):
        super().__init__(strategy='progressive')
        self.stages = [
            {'nodes': [10, 20], 'layers': [1], 'generations': 20},
            {'nodes': [30, 50], 'layers': [1, 2], 'generations': 30},
            {'nodes': [50, 100], 'layers': [2, 3], 'generations': 50}
        ]
    
    def progressive_search(self, dataset):
        best_params = None
        for stage in self.stages:
            # Constrain search space to current stage
            constrained_space = self.constrain_space(stage)
            # Optimize within this space
            stage_best = self.optimize_stage(constrained_space, dataset)
            # Use as starting point for next stage
            best_params = stage_best
        return best_params
```

### 3. Stability-Aware Optimization
```python
class StabilityAwareOptimizer(HAMMetaOptimizer):
    def __init__(self):
        super().__init__(strategy='stability_aware')
        self.stability_weight = 0.3  # Balance performance vs stability
    
    def fitness_function(self, hyperparams, dataset):
        performance = self.evaluate_performance(hyperparams, dataset)
        stability = self.evaluate_stability(hyperparams)
        
        # Penalize unstable configurations
        if stability < self.stability_threshold:
            penalty = -100 * (self.stability_threshold - stability)
        else:
            penalty = 0
            
        return (1 - self.stability_weight) * performance + \
               self.stability_weight * stability + penalty
    
    def evaluate_stability(self, hyperparams):
        # Test with multiple random seeds
        stability_scores = []
        for seed in range(10):
            ham = HAM(**hyperparams, seed=seed)
            # Run stability test
            score = self.run_stability_test(ham)
            stability_scores.append(score)
        return np.mean(stability_scores)
```

## Multi-Objective Fitness Function

```python
def multi_objective_fitness(hyperparams, task_suite):
    objectives = {
        'accuracy': 0.0,
        'stability': 0.0,
        'speed': 0.0,
        'memory': 0.0
    }
    
    ham = HAM(**hyperparams)
    
    for task in task_suite:
        # Accuracy on task
        acc = evaluate_accuracy(ham, task)
        objectives['accuracy'] += acc
        
        # Stability (state norm variance)
        stab = evaluate_stability(ham, task)
        objectives['stability'] += stab
        
        # Speed (training + inference time)
        speed = evaluate_speed(ham, task)
        objectives['speed'] += speed
        
        # Memory usage
        memory = evaluate_memory(ham, task)
        objectives['memory'] += memory
    
    # Normalize and weight
    weights = {'accuracy': 0.4, 'stability': 0.3, 'speed': 0.2, 'memory': 0.1}
    return sum(weights[k] * objectives[k] for k in objectives)
```

## Implementation Files

### Core Module: `ham/optimization/`
```
ham/optimization/
├── __init__.py
├── meta_optimizer.py          # Base HAMMetaOptimizer class
├── strategies/
│   ├── __init__.py
│   ├── task_adaptive.py       # TaskAdaptiveOptimizer
│   ├── progressive.py         # ProgressiveOptimizer
│   └── stability_aware.py     # StabilityAwareOptimizer
├── parameter_space.py         # HAM_PARAM_SPACE definition
├── fitness.py                 # Multi-objective fitness functions
└── utils.py                   # Optimization utilities
```

### Example Scripts: `examples/optimization/`
```
examples/optimization/
├── basic_optimization.py      # Simple optimization example
├── task_comparison.py         # Compare strategies across tasks
└── hyperparameter_analysis.py # Analyze parameter importance
```

## Configuration Integration

```python
# In config files
OPTIMIZATION_CONFIG = {
    'strategy': 'stability_aware',  # or 'task_adaptive', 'progressive'
    'population_size': 20,
    'generations': 50,
    'parallel_workers': 4,
    'task_suite': [
        {'type': 'sine_wave', 'weight': 0.3},
        {'type': 'classification', 'weight': 0.4},
        {'type': 'text', 'weight': 0.3}
    ],
    'objectives': {
        'accuracy': 0.4,
        'stability': 0.3,
        'speed': 0.2,
        'memory': 0.1
    }
}
```

## Usage Examples

### Basic Usage
```python
from ham.optimization import HAMMetaOptimizer

# Create optimizer
optimizer = HAMMetaOptimizer(strategy='stability_aware')

# Add evaluation tasks
optimizer.add_task('sine_wave', sine_data)
optimizer.add_task('classification', class_data)

# Optimize
best_params = optimizer.optimize()
print(f"Best parameters: {best_params}")

# Create optimized HAM
optimal_ham = HAM(**best_params)
```

### Strategy Comparison
```python
strategies = ['task_adaptive', 'progressive', 'stability_aware']
results = {}

for strategy in strategies:
    optimizer = HAMMetaOptimizer(strategy=strategy)
    best_params = optimizer.optimize(dataset)
    performance = evaluate_final_performance(best_params, test_data)
    results[strategy] = performance

print("Strategy comparison:", results)
```

## Integration with Existing HAM

### Modified HAM Constructor
```python
class HAM:
    def __init__(self, **kwargs):
        # Support both manual and optimized parameters
        if 'optimized_params' in kwargs:
            params = kwargs['optimized_params']
        else:
            params = kwargs
            
        # Initialize with parameters
        self.spectral_radius = params.get('spectral_radius', 0.9)
        # ... etc
```

### Optimization-Aware Training
```python
class OptimizedHAMTrainer:
    def __init__(self, optimization_config):
        self.optimizer = HAMMetaOptimizer(**optimization_config)
    
    def train_with_optimization(self, dataset):
        # Find optimal hyperparameters
        best_params = self.optimizer.optimize(dataset)
        
        # Train final model
        ham = HAM(**best_params)
        trainer = ReservoirTrainer(ham)
        return trainer.train(dataset)
```

## Testing and Validation

### Unit Tests
- Parameter space validation
- Strategy implementation correctness
- Fitness function behavior
- Stability evaluation accuracy

### Integration Tests
- End-to-end optimization runs
- Strategy comparison consistency
- Performance improvement validation

### Benchmarks
- Optimization time vs. manual tuning
- Final model performance comparison
- Stability across multiple runs

## Future Extensions

1. **Distributed Optimization**: Multi-machine parallel search
2. **Online Optimization**: Continuous hyperparameter adaptation
3. **Transfer Learning**: Use optimization results across similar tasks
4. **Automated Architecture Design**: Optimize HAM structure itself
5. **Multi-Task Optimization**: Single HAM optimal for multiple tasks

This meta-optimization system will make HAM much more accessible by automating the complex hyperparameter tuning process while respecting HAM's unique dynamical constraints.
