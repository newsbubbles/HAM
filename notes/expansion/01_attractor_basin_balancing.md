# Attractor Basin Balancing Implementation Plan

## Overview
Address class imbalance in HAM sequence classification by implementing multiple basin balancing strategies that prevent dominant classes from overwhelming minority classes in state space.

## Current Problem
- Class 1 (215 samples): 95% accuracy
- Classes 0,2 (60,225 samples): 0%, 20% accuracy
- Issue: Dominant classes create stronger attractor basins that "absorb" minority class trajectories

## Implementation Strategy

### Core Module: `ham/balancing/basin_balancer.py`

```python
from enum import Enum
from typing import Dict, List, Optional
import numpy as np

class BalancingStrategy(Enum):
    GEOMETRIC = "geometric"           # Scale by inverse class frequency
    DYNAMIC_EXPANSION = "dynamic"     # Adaptive basin radius expansion  
    STATE_PARTITIONING = "partition"  # Pre-allocate state space regions

class AttractorBasinBalancer:
    def __init__(self, strategy: BalancingStrategy = BalancingStrategy.GEOMETRIC):
        self.strategy = strategy
        self.class_weights = None
        self.partition_boundaries = None
        self.expansion_factors = None
    
    def fit(self, class_counts: Dict[int, int]):
        """Compute balancing parameters from training class distribution"""
        
    def balance_attractor_weights(self, weights: np.ndarray, class_id: int) -> np.ndarray:
        """Apply balancing to attractor weight matrices"""
        
    def balance_basin_radius(self, base_radius: float, class_id: int) -> float:
        """Compute balanced basin radius for class"""
        
    def get_state_partition(self, class_id: int, state_dim: int) -> tuple:
        """Get state space partition boundaries for class"""
```

### Integration Points

#### 1. HypergraphAttractorLayer Integration
```python
# In ham/core/hypergraph_layer.py
class HypergraphAttractorLayer:
    def __init__(self, ..., basin_balancer: Optional[AttractorBasinBalancer] = None):
        self.basin_balancer = basin_balancer
    
    def forward(self, x, class_hint=None):
        # Apply balancing if available
        if self.basin_balancer and class_hint is not None:
            weights = self.basin_balancer.balance_attractor_weights(self.weights, class_hint)
        else:
            weights = self.weights
        # Continue with normal forward pass...
```

#### 2. Sequence Classification Example Integration
```python
# In ham/examples/sequence_classification.py
def create_balanced_ham(self, class_counts: Dict[int, int], strategy: BalancingStrategy):
    balancer = AttractorBasinBalancer(strategy=strategy)
    balancer.fit(class_counts)
    
    return HypergraphAttractorLayer(
        nodes=self.num_nodes,
        state_dim=self.state_dim,
        basin_balancer=balancer
    )
```

### Implementation Details

#### Strategy 1: Geometric Balancing (Default)
```python
def _compute_geometric_weights(self, class_counts: Dict[int, int]) -> Dict[int, float]:
    """Scale attractor influence by inverse class frequency"""
    total_samples = sum(class_counts.values())
    min_count = min(class_counts.values())
    
    weights = {}
    for class_id, count in class_counts.items():
        # Inverse frequency weighting with smoothing
        weights[class_id] = np.sqrt(min_count / count)
    
    return weights
```

#### Strategy 2: Dynamic Basin Expansion
```python
def _compute_expansion_factors(self, class_counts: Dict[int, int]) -> Dict[int, float]:
    """Compute radius expansion factors for minority classes"""
    max_count = max(class_counts.values())
    
    factors = {}
    for class_id, count in class_counts.items():
        # Expand basin radius inversely to class size
        expansion = np.power(max_count / count, 0.33)  # Cube root for gentler scaling
        factors[class_id] = min(expansion, 3.0)  # Cap maximum expansion
    
    return factors
```

#### Strategy 3: State Space Partitioning
```python
def _compute_state_partitions(self, class_counts: Dict[int, int], state_dim: int) -> Dict[int, tuple]:
    """Pre-allocate state space regions to each class"""
    num_classes = len(class_counts)
    
    # Equal partitioning with overlap zones
    partition_size = state_dim // num_classes
    overlap_size = partition_size // 4  # 25% overlap
    
    partitions = {}
    for i, class_id in enumerate(sorted(class_counts.keys())):
        start = max(0, i * partition_size - overlap_size)
        end = min(state_dim, (i + 1) * partition_size + overlap_size)
        partitions[class_id] = (start, end)
    
    return partitions
```

### Configuration Integration

#### Config Schema Addition
```python
# In ham/config/config.py
@dataclass
class BalancingConfig:
    enabled: bool = False
    strategy: str = "geometric"  # geometric, dynamic, partition
    geometric_smoothing: float = 1.0
    expansion_max_factor: float = 3.0
    partition_overlap_ratio: float = 0.25

@dataclass
class HAMConfig:
    # ... existing fields
    balancing: BalancingConfig = field(default_factory=BalancingConfig)
```

### Testing Strategy

#### Unit Tests
- Test each balancing strategy in isolation
- Verify weight/radius/partition computations
- Test edge cases (single class, equal classes)

#### Integration Tests
- Compare balanced vs unbalanced on imbalanced datasets
- Measure per-class accuracy improvements
- Test computational overhead

#### Benchmark Datasets
- Synthetic imbalanced sequences (10:100:1000 ratio)
- Real-world imbalanced datasets
- Extreme imbalance scenarios

### Performance Considerations

#### Computational Overhead
- Geometric: O(1) per forward pass
- Dynamic: O(1) per forward pass
- Partition: O(1) per forward pass
- All strategies have minimal overhead

#### Memory Usage
- Store balancing parameters once during fit()
- No significant memory increase during inference

### Usage Examples

```python
# Basic usage with default geometric balancing
balancer = AttractorBasinBalancer()  # defaults to geometric
ham_layer = HypergraphAttractorLayer(nodes=30, basin_balancer=balancer)

# Advanced usage with dynamic expansion
balancer = AttractorBasinBalancer(strategy=BalancingStrategy.DYNAMIC_EXPANSION)
balancer.fit(class_counts={0: 50, 1: 200, 2: 25})  # Fit to training distribution

# In training loop
for batch in dataloader:
    states = ham_layer(batch.sequences, class_hint=batch.labels)
```

### Expected Outcomes

#### Success Metrics
- Improved per-class accuracy balance
- Reduced accuracy variance across classes
- Maintained or improved overall accuracy
- Stable training dynamics

#### Failure Modes to Monitor
- Over-correction leading to reverse imbalance
- Training instability from aggressive balancing
- Computational overhead in large-scale scenarios

### Future Extensions

#### Adaptive Balancing
- Online adjustment based on validation performance
- Curriculum learning with gradually increasing balancing

#### Multi-Task Balancing
- Balance across multiple tasks simultaneously
- Hierarchical balancing for nested class structures

#### Theoretical Analysis
- Mathematical analysis of attractor basin dynamics
- Convergence guarantees for balanced attractors
