# HAM Text Prediction Design

## Architecture Overview

```
Tokens → Embeddings → HAM Layers → Language Head → Next Token Probabilities
  ↓         ↓            ↓             ↓              ↓
["cat"]   [0.1,...]   Attractor    [logits]     P("sat"|"cat")
          [0.3,...]   Dynamics     [...]        P("ran"|"cat")
          [...]       [states]     [...]        P("..."|"cat")
```

## Key Components

### 1. Token Embedding Layer
```python
class TokenEmbedding:
    def __init__(self, vocab_size, embed_dim):
        self.embeddings = np.random.randn(vocab_size, embed_dim)
        self.positional = np.random.randn(max_seq_len, embed_dim)
    
    def forward(self, token_ids, positions):
        token_embeds = self.embeddings[token_ids]  # (seq_len, embed_dim)
        pos_embeds = self.positional[positions]    # (seq_len, embed_dim)
        return token_embeds + pos_embeds
```

### 2. HAM Language Layer
```python
class HAMLanguageLayer(HypergraphAttractorLayer):
    """HAM layer adapted for sequential text processing."""
    
    def __init__(self, vocab_size, embed_dim, num_nodes, state_dim, **kwargs):
        super().__init__(
            num_nodes=num_nodes,
            state_dim=state_dim, 
            input_dim=embed_dim,  # Takes token embeddings
            **kwargs
        )
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        
        # Attention-like mechanism for token relevance
        self.token_attention = np.random.randn(embed_dim, num_nodes)
    
    def process_sequence(self, token_embeddings):
        """Process a sequence of token embeddings."""
        self.reset_state()
        states = []
        
        for t, embed in enumerate(token_embeddings):
            # Compute attention weights for this token
            attn_weights = softmax(embed @ self.token_attention)
            
            # Modulate input based on attention
            modulated_input = embed * attn_weights.mean()
            
            # Step attractor dynamics
            state = self.step(modulated_input)
            states.append(self.get_state_vector())
        
        return np.array(states)  # (seq_len, total_state_dim)
```

### 3. Language Modeling Head
```python
class LanguageModelingHead:
    """Convert HAM states to next-token predictions."""
    
    def __init__(self, state_dim, vocab_size, hidden_dim=None):
        self.state_dim = state_dim
        self.vocab_size = vocab_size
        
        if hidden_dim is None:
            # Direct projection
            self.W_out = np.random.randn(state_dim, vocab_size) * 0.1
        else:
            # Two-layer projection
            self.W_hidden = np.random.randn(state_dim, hidden_dim) * 0.1
            self.W_out = np.random.randn(hidden_dim, vocab_size) * 0.1
            self.hidden_dim = hidden_dim
        
        self.bias = np.zeros(vocab_size)
    
    def forward(self, state):
        """Convert state to next-token logits."""
        if hasattr(self, 'hidden_dim'):
            # Two-layer
            hidden = np.tanh(state @ self.W_hidden)
            logits = hidden @ self.W_out + self.bias
        else:
            # Direct
            logits = state @ self.W_out + self.bias
        
        return logits
    
    def predict_next_token(self, state, temperature=1.0):
        """Sample next token from state."""
        logits = self.forward(state) / temperature
        probs = softmax(logits)
        return np.random.choice(self.vocab_size, p=probs)
```

### 4. Complete HAM Language Model
```python
class HAMLanguageModel:
    """Complete language model using HAM architecture."""
    
    def __init__(self, vocab_size, embed_dim=128, num_nodes=200, state_dim=8):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        
        # Components
        self.embeddings = TokenEmbedding(vocab_size, embed_dim)
        self.ham_layer = HAMLanguageLayer(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            num_nodes=num_nodes,
            state_dim=state_dim,
            leak=0.2,
            spectral_radius=0.95,
            connectivity=0.1,
        )
        self.lm_head = LanguageModelingHead(
            state_dim=num_nodes * state_dim,
            vocab_size=vocab_size,
            hidden_dim=embed_dim,
        )
    
    def forward(self, token_ids):
        """Forward pass: tokens → embeddings → HAM → predictions."""
        seq_len = len(token_ids)
        positions = np.arange(seq_len)
        
        # Embed tokens
        embeddings = self.embeddings.forward(token_ids, positions)
        
        # Process through HAM
        ham_states = self.ham_layer.process_sequence(embeddings)
        
        # Predict next tokens for each position
        next_token_logits = []
        for state in ham_states:
            logits = self.lm_head.forward(state)
            next_token_logits.append(logits)
        
        return np.array(next_token_logits)  # (seq_len, vocab_size)
    
    def generate_text(self, prompt_tokens, max_length=50, temperature=1.0):
        """Generate text continuation from prompt."""
        generated = prompt_tokens.copy()
        
        for _ in range(max_length):
            # Get current sequence state
            logits_seq = self.forward(generated)
            current_state = self.ham_layer.get_state_vector()
            
            # Predict next token
            next_token = self.lm_head.predict_next_token(
                current_state, temperature=temperature
            )
            
            generated.append(next_token)
            
            # Stop at end token (if using one)
            if next_token == self.vocab_size - 1:  # Assuming last token is <EOS>
                break
        
        return generated
```

## Training Strategy

### Option 1: Reservoir Approach (Fast)
```python
class HAMLanguageTrainer:
    def train_reservoir_style(self, model, text_sequences):
        """Train only the language head, freeze HAM dynamics."""
        
        # Collect HAM states for all sequences
        all_states = []
        all_targets = []
        
        for sequence in text_sequences:
            token_ids = sequence[:-1]  # Input tokens
            target_ids = sequence[1:]  # Target next tokens
            
            # Get HAM states
            embeddings = model.embeddings.forward(token_ids, positions)
            states = model.ham_layer.process_sequence(embeddings)
            
            all_states.extend(states)
            all_targets.extend(target_ids)
        
        # Train language head with ridge regression
        X = np.array(all_states)  # (total_tokens, state_dim)
        Y = np.eye(model.vocab_size)[all_targets]  # One-hot targets
        
        # Ridge regression for W_out
        XtX = X.T @ X + self.ridge_lambda * np.eye(X.shape[1])
        XtY = X.T @ Y
        W_out = np.linalg.solve(XtX, XtY)
        
        model.lm_head.W_out = W_out
```

### Option 2: End-to-End Training (Slower, Better)
```python
def train_end_to_end(model, text_sequences, learning_rate=1e-3):
    """Train entire model including HAM weights."""
    # This would require JAX/PyTorch for autodiff through the dynamics
    # Gradient computation through attractor dynamics is complex
    pass
```

## Key Innovations

### 1. **Attractor Semantics**
- Each attractor basin represents a **semantic cluster**
- Similar contexts converge to similar attractors
- Natural hierarchical organization emerges

### 2. **Dynamic Context Window**
- Traditional transformers: Fixed attention window
- HAM: **Infinite memory** through attractor states
- Context compression via dynamics

### 3. **Computational Efficiency**
- No attention computation (O(n²) → O(n))
- Parallel attractor updates
- Reservoir training (no backprop through time)

## Challenges & Solutions

### Challenge 1: Vocabulary Scaling
**Problem**: Large vocabularies (50k+ tokens)
**Solution**: 
- Hierarchical softmax
- Subword tokenization (BPE)
- Embedding compression

### Challenge 2: Long Sequences
**Problem**: Very long texts (books, documents)
**Solution**:
- Sliding window training
- Hierarchical HAM (multiple timescales)
- Memory compression via attractors

### Challenge 3: Cold Start
**Problem**: No pretraining like BERT/GPT
**Solution**:
- Transfer embeddings from pretrained models
- Curriculum learning (short → long sequences)
- Multi-task training

## Comparison to Transformers

| Aspect | Transformers | HAM Language Model |
|--------|--------------|--------------------|
| Memory | Attention (O(n²)) | Attractor states (O(1)) |
| Training | Full backprop | Reservoir + ridge regression |
| Sequence Length | Limited by memory | Theoretically unlimited |
| Interpretability | Attention weights | Attractor basins |
| Scaling Laws | Well-established | Unknown |
| Computational | GPU-heavy | More CPU-friendly |

## Next Steps

1. **Implement prototype** on small vocabulary
2. **Compare to simple RNN/LSTM** on toy tasks
3. **Scale to real datasets** (WikiText, etc.)
4. **Analyze attractor semantics** 
5. **Optimize for efficiency**

## Research Questions

- Do attractor basins learn meaningful semantic clusters?
- How does performance scale with vocabulary size?
- Can we achieve transformer-level performance?
- What's the effective "context window" of attractor memory?
- How do we handle rare tokens and out-of-vocabulary words?
