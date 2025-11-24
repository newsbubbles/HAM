# HAM Attractor Attention Implementation Plan

## Overview
Implement attention mechanisms based on attractor dynamics rather than traditional learned query/key/value transformations. This maintains HAM's philosophy of gradient-free, dynamical computation.

## Core Concept: Resonance-Based Attention

Instead of computing attention as `softmax(QK^T)V`, we use **attractor resonance**:
- **Attractors** act as "query" patterns
- **Input states** resonate with attractors based on dynamical similarity
- **Attention weights** emerge from resonance strength
- **No backpropagation** through attention mechanism

## Attractor Attention Architecture

### Core AttractorAttention Class
```python
class AttractorAttention:
    def __init__(self, 
                 num_attractors=8,
                 state_dim=16, 
                 resonance_type='euclidean',
                 temperature=1.0,
                 learnable_attractors=True):
        self.num_attractors = num_attractors
        self.state_dim = state_dim
        self.resonance_type = resonance_type
        self.temperature = temperature
        self.learnable_attractors = learnable_attractors
        
        # Initialize attractor patterns
        if learnable_attractors:
            self.attractors = self._init_learnable_attractors()
        else:
            self.attractors = self._init_fixed_attractors()
```

### Resonance Functions
```python
class ResonanceFunctions:
    @staticmethod
    def euclidean_resonance(states, attractors):
        # Higher resonance = lower distance
        distances = torch.cdist(states, attractors)  # [batch, seq, attractors]
        return 1.0 / (1.0 + distances)
    
    @staticmethod
    def cosine_resonance(states, attractors):
        # Cosine similarity as resonance
        states_norm = F.normalize(states, dim=-1)
        attractors_norm = F.normalize(attractors, dim=-1)
        return torch.matmul(states_norm, attractors_norm.T)
    
    @staticmethod
    def dynamical_resonance(states, attractors, ham_layer):
        # How much would each state be attracted to each attractor?
        resonances = []
        for attractor in attractors:
            # Simulate one step of HAM dynamics toward attractor
            attraction_force = ham_layer.compute_attraction(states, attractor)
            resonance = torch.norm(attraction_force, dim=-1)
            resonances.append(resonance)
        return torch.stack(resonances, dim=-1)
    
    @staticmethod
    def energy_resonance(states, attractors):
        # Energy landscape-based resonance
        energies = []
        for attractor in attractors:
            # Compute "energy" of state relative to attractor
            energy = -torch.sum((states - attractor) ** 2, dim=-1)
            energies.append(energy)
        return torch.stack(energies, dim=-1)
```

## Four Attention Variants

### 1. Self-Attention with Attractors
```python
class AttractorSelfAttention(AttractorAttention):
    def forward(self, states):
        # states: [batch, seq_len, state_dim]
        batch_size, seq_len, state_dim = states.shape
        
        # Compute resonance between each state and attractors
        resonance = self.compute_resonance(states, self.attractors)
        # resonance: [batch, seq_len, num_attractors]
        
        # Attention weights via softmax over attractors
        attention_weights = F.softmax(resonance / self.temperature, dim=-1)
        
        # Weighted combination of attractor patterns
        attended_output = torch.matmul(attention_weights, self.attractors)
        # attended_output: [batch, seq_len, state_dim]
        
        # Residual connection
        return states + attended_output
```

### 2. Cross-Attention with Attractors
```python
class AttractorCrossAttention(AttractorAttention):
    def forward(self, query_states, key_value_states):
        # Query states attend to key_value_states via attractors
        
        # Compute query resonance with attractors
        query_resonance = self.compute_resonance(query_states, self.attractors)
        
        # Compute key resonance with attractors  
        key_resonance = self.compute_resonance(key_value_states, self.attractors)
        
        # Cross-attention: query attractors attend to key states
        cross_attention = torch.matmul(query_resonance, key_resonance.transpose(-2, -1))
        cross_weights = F.softmax(cross_attention, dim=-1)
        
        # Apply attention to key_value_states
        attended_output = torch.matmul(cross_weights, key_value_states)
        
        return attended_output
```

### 3. Multi-Head Attractor Attention
```python
class MultiHeadAttractorAttention(nn.Module):
    def __init__(self, num_heads=4, **attention_kwargs):
        super().__init__()
        self.num_heads = num_heads
        self.heads = nn.ModuleList([
            AttractorSelfAttention(**attention_kwargs) 
            for _ in range(num_heads)
        ])
        self.output_projection = nn.Linear(
            num_heads * attention_kwargs['state_dim'],
            attention_kwargs['state_dim']
        )
    
    def forward(self, states):
        # Apply each attention head
        head_outputs = [head(states) for head in self.heads]
        
        # Concatenate head outputs
        concatenated = torch.cat(head_outputs, dim=-1)
        
        # Project back to original dimension
        return self.output_projection(concatenated)
```

### 4. Hierarchical Attractor Attention
```python
class HierarchicalAttractorAttention(nn.Module):
    def __init__(self, levels=[4, 8, 16], state_dim=32):
        super().__init__()
        self.levels = levels
        self.attention_layers = nn.ModuleList([
            AttractorSelfAttention(num_attractors=level, state_dim=state_dim)
            for level in levels
        ])
    
    def forward(self, states):
        # Apply attention at multiple scales
        outputs = []
        current_states = states
        
        for attention_layer in self.attention_layers:
            attended = attention_layer(current_states)
            outputs.append(attended)
            current_states = attended  # Feed forward through hierarchy
        
        # Combine outputs from all levels
        return sum(outputs) / len(outputs)
```

## Learnable vs Fixed Attractors

### Fixed Attractors (Pure HAM Philosophy)
```python
class FixedAttractorPatterns:
    @staticmethod
    def random_fixed(num_attractors, state_dim, seed=42):
        np.random.seed(seed)
        return np.random.randn(num_attractors, state_dim)
    
    @staticmethod
    def geometric_patterns(num_attractors, state_dim):
        # Create attractors on unit sphere
        attractors = []
        for i in range(num_attractors):
            angle = 2 * np.pi * i / num_attractors
            pattern = np.zeros(state_dim)
            pattern[0] = np.cos(angle)
            pattern[1] = np.sin(angle)
            attractors.append(pattern)
        return np.array(attractors)
    
    @staticmethod
    def frequency_patterns(num_attractors, state_dim):
        # Different frequency components as attractors
        attractors = []
        for freq in range(1, num_attractors + 1):
            t = np.linspace(0, 2*np.pi, state_dim)
            pattern = np.sin(freq * t)
            attractors.append(pattern)
        return np.array(attractors)
```

### Learnable Attractors (Hybrid Approach)
```python
class LearnableAttractors(nn.Module):
    def __init__(self, num_attractors, state_dim, update_rule='ridge'):
        super().__init__()
        self.num_attractors = num_attractors
        self.state_dim = state_dim
        self.update_rule = update_rule
        
        # Initialize attractors
        self.attractors = nn.Parameter(
            torch.randn(num_attractors, state_dim) * 0.1
        )
    
    def update_attractors_ridge(self, states, attention_weights):
        # Update attractors using ridge regression (no backprop!)
        for i in range(self.num_attractors):
            weights = attention_weights[:, :, i].flatten()  # How much this attractor was used
            targets = states.view(-1, self.state_dim)  # What it should represent
            
            # Ridge regression update
            X = weights.unsqueeze(1).expand(-1, self.state_dim)
            y = targets
            
            # Solve: X^T X β = X^T y
            XtX = torch.matmul(X.T, X) + 0.001 * torch.eye(self.state_dim)
            Xty = torch.matmul(X.T, y)
            new_attractor = torch.solve(Xty.unsqueeze(1), XtX).solution.squeeze()
            
            # Update attractor (exponential moving average)
            self.attractors.data[i] = 0.9 * self.attractors.data[i] + 0.1 * new_attractor
```

## Integration with HAM

### HAM + Attractor Attention Layer
```python
class HAMWithAttention(nn.Module):
    def __init__(self, ham_config, attention_config):
        super().__init__()
        self.ham = HypergraphAttractorLayer(**ham_config)
        self.attention = AttractorSelfAttention(**attention_config)
        self.layer_norm = nn.LayerNorm(ham_config['state_dim'])
    
    def forward(self, inputs, states):
        # HAM dynamics step
        new_states = self.ham(inputs, states)
        
        # Apply attractor attention
        attended_states = self.attention(new_states.unsqueeze(1)).squeeze(1)
        
        # Layer normalization and residual
        output = self.layer_norm(new_states + attended_states)
        
        return output
```

### Attention-Enhanced Text Prediction
```python
class AttentionHAMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, ham_config, attention_config):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.ham_attention = HAMWithAttention(ham_config, attention_config)
        self.language_head = nn.Linear(ham_config['state_dim'], vocab_size)
    
    def forward(self, token_sequence):
        # Embed tokens
        embedded = self.embedding(token_sequence)  # [batch, seq, embed]
        
        # Process through HAM with attention
        states = torch.zeros(embedded.shape[0], ham_config['state_dim'])
        outputs = []
        
        for t in range(embedded.shape[1]):
            states = self.ham_attention(embedded[:, t], states)
            outputs.append(states)
        
        # Stack outputs and predict next tokens
        stacked_outputs = torch.stack(outputs, dim=1)  # [batch, seq, state_dim]
        logits = self.language_head(stacked_outputs)   # [batch, seq, vocab]
        
        return logits
```

## Implementation Files

### Core Module: `ham/attention/`
```
ham/attention/
├── __init__.py
├── attractor_attention.py     # Base AttractorAttention class
├── resonance.py               # ResonanceFunctions
├── variants/
│   ├── __init__.py
│   ├── self_attention.py      # AttractorSelfAttention
│   ├── cross_attention.py     # AttractorCrossAttention
│   ├── multi_head.py          # MultiHeadAttractorAttention
│   └── hierarchical.py        # HierarchicalAttractorAttention
├── attractors/
│   ├── __init__.py
│   ├── fixed.py               # FixedAttractorPatterns
│   └── learnable.py           # LearnableAttractors
└── integration.py             # HAMWithAttention
```

### Example Scripts: `examples/attention/`
```
examples/attention/
├── basic_attention.py         # Simple attractor attention demo
├── attention_comparison.py    # Compare different attention types
├── language_with_attention.py # Text prediction with attention
└── attention_visualization.py # Visualize attention patterns
```

## Configuration Integration

```python
# In config files
ATTENTION_CONFIG = {
    'type': 'self_attention',  # 'self', 'cross', 'multi_head', 'hierarchical'
    'num_attractors': 8,
    'resonance_type': 'dynamical',  # 'euclidean', 'cosine', 'dynamical', 'energy'
    'temperature': 1.0,
    'learnable_attractors': False,  # True for hybrid approach
    'attractor_init': 'geometric',  # 'random', 'geometric', 'frequency'
    
    # Multi-head specific
    'num_heads': 4,
    
    # Hierarchical specific
    'hierarchy_levels': [4, 8, 16],
    
    # Learnable specific
    'update_rule': 'ridge',  # 'ridge', 'ema'
    'learning_rate': 0.01
}
```

## Usage Examples

### Basic Attention
```python
from ham.attention import AttractorSelfAttention

# Create attention layer
attention = AttractorSelfAttention(
    num_attractors=8,
    state_dim=16,
    resonance_type='dynamical'
)

# Apply to HAM states
states = torch.randn(32, 20, 16)  # [batch, seq, dim]
attended = attention(states)
print(f"Attended shape: {attended.shape}")  # [32, 20, 16]
```

### Language Model with Attention
```python
from ham.attention.integration import AttentionHAMLanguageModel

model = AttentionHAMLanguageModel(
    vocab_size=1000,
    embed_dim=32,
    ham_config={'nodes': 30, 'state_dim': 16},
    attention_config={'num_attractors': 8, 'resonance_type': 'cosine'}
)

tokens = torch.randint(0, 1000, (16, 10))  # [batch, seq]
logits = model(tokens)
print(f"Logits shape: {logits.shape}")  # [16, 10, 1000]
```

## Testing and Validation

### Unit Tests
- Resonance function correctness
- Attention weight normalization
- Attractor update mechanisms
- Integration with HAM layers

### Attention Pattern Analysis
- Visualize which attractors activate for different inputs
- Measure attention entropy and diversity
- Compare attention patterns across resonance types

### Performance Comparisons
- HAM vs HAM+Attention on language tasks
- Different attention variants on same task
- Computational overhead analysis

## Theoretical Considerations

### Why This Approach Makes Sense
1. **Consistent with HAM Philosophy**: No backpropagation through recurrent connections
2. **Dynamically Grounded**: Attention emerges from attractor dynamics
3. **Biologically Plausible**: Resembles neural competition and resonance
4. **Computationally Efficient**: Simple distance/similarity computations

### Potential Advantages
1. **Stable Training**: No gradient explosion through attention
2. **Interpretable**: Attention patterns correspond to attractor activation
3. **Fast Computation**: No complex matrix operations
4. **Modular**: Can be added to any HAM layer

### Limitations
1. **Limited Expressiveness**: Simpler than learned Q/K/V attention
2. **Fixed Capacity**: Number of attractors limits attention complexity
3. **Local Minima**: Fixed attractors might not be optimal

This attractor-based attention system maintains HAM's core philosophy while adding the representational power of attention mechanisms. It's a novel approach that could provide unique advantages in terms of stability and interpretability.
