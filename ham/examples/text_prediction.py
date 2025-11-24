"""
Text prediction example for HAM networks.

This demonstrates adapting HAM architecture for language modeling tasks,
showing how continuous attractor dynamics can be used for discrete token prediction.
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
import re
from collections import Counter

from ..layers.hypergraph_attractor_layer import HypergraphAttractorLayer
from ..layers.readout_head import ReadoutHead
from ..training.reservoir_trainer import ReservoirTrainer


def softmax(x, temperature=1.0):
    """Numerically stable softmax with temperature."""
    x = x / temperature
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


class SimpleTokenizer:
    """Simple word-level tokenizer for demonstration."""
    
    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_built = False
        
        # Special tokens
        self.PAD_TOKEN = "<PAD>"
        self.UNK_TOKEN = "<UNK>"
        self.START_TOKEN = "<START>"
        self.END_TOKEN = "<END>"
    
    def build_vocab(self, texts: List[str]):
        """Build vocabulary from text corpus."""
        # Tokenize all texts and count words
        word_counts = Counter()
        for text in texts:
            words = self._tokenize_text(text)
            word_counts.update(words)
        
        # Build vocabulary with most frequent words
        special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.START_TOKEN, self.END_TOKEN]
        vocab_words = special_tokens + [word for word, _ in word_counts.most_common(self.vocab_size - len(special_tokens))]
        
        self.word_to_id = {word: i for i, word in enumerate(vocab_words)}
        self.id_to_word = {i: word for word, i in self.word_to_id.items()}
        self.vocab_built = True
        
        print(f"Built vocabulary with {len(self.word_to_id)} words")
        print(f"Most common words: {vocab_words[4:14]}")
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Simple word tokenization."""
        # Convert to lowercase and split on whitespace/punctuation
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        return words
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Convert text to token IDs."""
        if not self.vocab_built:
            raise ValueError("Must build vocabulary first")
        
        words = self._tokenize_text(text)
        
        if add_special_tokens:
            words = [self.START_TOKEN] + words + [self.END_TOKEN]
        
        token_ids = []
        for word in words:
            if word in self.word_to_id:
                token_ids.append(self.word_to_id[word])
            else:
                token_ids.append(self.word_to_id[self.UNK_TOKEN])
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text."""
        words = []
        for token_id in token_ids:
            if token_id in self.id_to_word:
                word = self.id_to_word[token_id]
                if word not in [self.PAD_TOKEN, self.START_TOKEN, self.END_TOKEN]:
                    words.append(word)
        return " ".join(words)


class TokenEmbedding:
    """Token embedding layer with positional encoding."""
    
    def __init__(self, vocab_size: int, embed_dim: int, max_seq_len: int = 512, seed: Optional[int] = None):
        if seed is not None:
            np.random.seed(seed)
        
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.max_seq_len = max_seq_len
        
        # Token embeddings
        self.token_embeddings = np.random.randn(vocab_size, embed_dim) * 0.1
        
        # Positional embeddings (learned)
        self.positional_embeddings = np.random.randn(max_seq_len, embed_dim) * 0.01
    
    def forward(self, token_ids: List[int]) -> np.ndarray:
        """Convert token IDs to embeddings."""
        seq_len = len(token_ids)
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum {self.max_seq_len}")
        
        # Get token embeddings
        token_embeds = self.token_embeddings[token_ids]  # (seq_len, embed_dim)
        
        # Add positional embeddings
        pos_embeds = self.positional_embeddings[:seq_len]  # (seq_len, embed_dim)
        
        return token_embeds + pos_embeds


class HAMLanguageLayer:
    """HAM layer adapted for sequential text processing."""
    
    def __init__(
        self,
        embed_dim: int,
        num_nodes: int,
        state_dim: int,
        leak: float = 0.2,
        spectral_radius: float = 0.95,
        connectivity: float = 0.1,
        seed: Optional[int] = None,
    ):
        self.embed_dim = embed_dim
        
        # Core HAM layer
        self.ham_layer = HypergraphAttractorLayer(
            num_nodes=num_nodes,
            state_dim=state_dim,
            input_dim=embed_dim,
            leak=leak,
            spectral_radius=spectral_radius,
            connectivity=connectivity,
            seed=seed,
        )
    
    def reset_state(self):
        """Reset the attractor states."""
        self.ham_layer.reset_state()
    
    def process_sequence(self, embeddings: np.ndarray) -> np.ndarray:
        """Process a sequence of token embeddings."""
        seq_len, embed_dim = embeddings.shape
        states = []
        
        for t in range(seq_len):
            # Step attractor dynamics with current token embedding
            self.ham_layer.step(embeddings[t])
            
            # Collect state vector
            state_vec = self.ham_layer.get_state_vector()
            states.append(state_vec)
        
        return np.array(states)  # (seq_len, total_state_dim)
    
    def get_final_state(self) -> np.ndarray:
        """Get the final attractor state after processing sequence."""
        return self.ham_layer.get_state_vector()
    
    @property
    def output_dim(self) -> int:
        return self.ham_layer.output_dim


class LanguageModelingHead:
    """Convert HAM states to next-token predictions."""
    
    def __init__(self, state_dim: int, vocab_size: int, bias: bool = True):
        self.state_dim = state_dim
        self.vocab_size = vocab_size
        self.bias = bias
        
        # Initialize weights
        self.W = np.random.randn(state_dim, vocab_size) * 0.01
        if bias:
            self.b = np.zeros(vocab_size)
    
    def forward(self, state: np.ndarray) -> np.ndarray:
        """Convert state to next-token logits."""
        if state.ndim == 1:
            # Single state vector
            logits = state @ self.W
            if self.bias:
                logits += self.b
        else:
            # Batch of state vectors
            logits = state @ self.W
            if self.bias:
                logits += self.b[None, :]
        
        return logits
    
    def set_weights(self, W: np.ndarray, b: Optional[np.ndarray] = None):
        """Set the layer weights."""
        self.W = W
        if b is not None and self.bias:
            self.b = b
    
    def predict_next_token(self, state: np.ndarray, temperature: float = 1.0) -> int:
        """Sample next token from state."""
        logits = self.forward(state)
        probs = softmax(logits, temperature=temperature)
        return np.random.choice(self.vocab_size, p=probs)


class HAMLanguageModel:
    """Complete language model using HAM architecture."""
    
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_nodes: int = 100,
        state_dim: int = 6,
        max_seq_len: int = 128,
        seed: Optional[int] = None,
    ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.max_seq_len = max_seq_len
        
        if seed is not None:
            np.random.seed(seed)
        
        # Components
        self.embeddings = TokenEmbedding(
            vocab_size=vocab_size,
            embed_dim=embed_dim,
            max_seq_len=max_seq_len,
            seed=seed,
        )
        
        self.ham_layer = HAMLanguageLayer(
            embed_dim=embed_dim,
            num_nodes=num_nodes,
            state_dim=state_dim,
            leak=0.2,
            spectral_radius=0.95,
            connectivity=0.1,
            seed=seed,
        )
        
        self.lm_head = LanguageModelingHead(
            state_dim=num_nodes * state_dim,
            vocab_size=vocab_size,
            bias=True,
        )
    
    def forward(self, token_ids: List[int]) -> np.ndarray:
        """Forward pass: tokens → embeddings → HAM → predictions."""
        # Embed tokens
        embeddings = self.embeddings.forward(token_ids)
        
        # Reset HAM state
        self.ham_layer.reset_state()
        
        # Process through HAM
        ham_states = self.ham_layer.process_sequence(embeddings)
        
        # Predict next tokens for each position
        next_token_logits = self.lm_head.forward(ham_states)
        
        return next_token_logits  # (seq_len, vocab_size)
    
    def generate_text(
        self,
        prompt_tokens: List[int],
        max_length: int = 50,
        temperature: float = 1.0,
        stop_tokens: Optional[List[int]] = None,
    ) -> List[int]:
        """Generate text continuation from prompt."""
        if stop_tokens is None:
            stop_tokens = []
        
        generated = prompt_tokens.copy()
        
        for _ in range(max_length):
            # Get logits for current sequence
            logits_seq = self.forward(generated)
            
            # Use final state for next token prediction
            final_state = self.ham_layer.get_final_state()
            next_token = self.lm_head.predict_next_token(
                final_state, temperature=temperature
            )
            
            generated.append(next_token)
            
            # Stop at end tokens
            if next_token in stop_tokens:
                break
        
        return generated


class TextPredictionExample:
    """Example demonstrating HAM on text prediction."""
    
    def __init__(
        self,
        vocab_size: int = 500,
        embed_dim: int = 32,
        num_nodes: int = 50,
        state_dim: int = 4,
        seed: Optional[int] = 42,
    ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize components
        self.tokenizer = SimpleTokenizer(vocab_size=vocab_size)
        self.model = None
        self.trainer = None
        
        # Data storage
        self.train_texts = None
        self.train_sequences = None
    
    def prepare_data(self, texts: List[str], max_seq_len: int = 32) -> List[List[int]]:
        """Prepare text data for training."""
        print("Preparing text data...")
        
        # Build vocabulary
        self.tokenizer.build_vocab(texts)
        
        # Tokenize all texts
        sequences = []
        for text in texts:
            token_ids = self.tokenizer.encode(text, add_special_tokens=True)
            
            # Split long sequences into chunks
            for i in range(0, len(token_ids), max_seq_len):
                chunk = token_ids[i:i + max_seq_len]
                if len(chunk) > 2:  # At least a few tokens
                    sequences.append(chunk)
        
        self.train_texts = texts
        self.train_sequences = sequences
        
        print(f"Created {len(sequences)} training sequences")
        print(f"Average sequence length: {np.mean([len(s) for s in sequences]):.1f}")
        
        return sequences
    
    def train(self, ridge_lambda: float = 1e-3) -> dict:
        """Train the HAM language model."""
        if self.train_sequences is None:
            raise ValueError("Must prepare data first")
        
        print("Training HAM language model...")
        
        # Initialize model
        self.model = HAMLanguageModel(
            vocab_size=self.tokenizer.vocab_size,
            embed_dim=self.embed_dim,
            num_nodes=self.num_nodes,
            state_dim=self.state_dim,
            seed=self.seed,
        )
        
        # Collect training data for readout
        all_states = []
        all_targets = []
        
        print("Collecting HAM states from training sequences...")
        
        for seq_idx, sequence in enumerate(self.train_sequences):
            if seq_idx % 50 == 0:
                print(f"Processing sequence {seq_idx + 1}/{len(self.train_sequences)}")
            
            if len(sequence) < 2:
                continue
            
            # Input tokens (all but last)
            input_tokens = sequence[:-1]
            # Target tokens (all but first)
            target_tokens = sequence[1:]
            
            # Get embeddings and process through HAM
            embeddings = self.model.embeddings.forward(input_tokens)
            self.model.ham_layer.reset_state()
            states = self.model.ham_layer.process_sequence(embeddings)
            
            # Collect states and targets
            all_states.extend(states)
            all_targets.extend(target_tokens)
        
        # Convert to arrays
        X = np.array(all_states)  # (total_tokens, state_dim)
        Y_indices = np.array(all_targets)  # (total_tokens,)
        Y = np.eye(self.tokenizer.vocab_size)[Y_indices]  # One-hot targets
        
        print(f"Training readout on {X.shape[0]} token predictions...")
        print(f"State dimension: {X.shape[1]}, Vocabulary size: {Y.shape[1]}")
        
        # Ridge regression for language modeling head
        XtX = X.T @ X + ridge_lambda * np.eye(X.shape[1])
        XtY = X.T @ Y
        
        try:
            W_out = np.linalg.solve(XtX, XtY)
        except np.linalg.LinAlgError:
            print("Warning: Using pseudoinverse for singular matrix")
            W_out = np.linalg.pinv(XtX) @ XtY
        
        # Set weights in language modeling head
        self.model.lm_head.set_weights(W_out)
        
        print("Training completed!")
        
        return {
            'W_out': W_out,
            'num_sequences': len(self.train_sequences),
            'num_tokens': X.shape[0],
            'vocab_size': self.tokenizer.vocab_size,
        }
    
    def evaluate_perplexity(self, test_sequences: Optional[List[List[int]]] = None) -> float:
        """Evaluate model perplexity on test sequences."""
        if self.model is None:
            raise ValueError("Must train model first")
        
        if test_sequences is None:
            # Use a subset of training sequences for evaluation
            test_sequences = self.train_sequences[:min(20, len(self.train_sequences))]
        
        total_log_prob = 0.0
        total_tokens = 0
        
        for sequence in test_sequences:
            if len(sequence) < 2:
                continue
            
            # Get predictions for sequence
            logits_seq = self.model.forward(sequence[:-1])
            target_tokens = sequence[1:]
            
            # Compute log probabilities
            for t, (logits, target) in enumerate(zip(logits_seq, target_tokens)):
                probs = softmax(logits)
                log_prob = np.log(probs[target] + 1e-10)  # Avoid log(0)
                total_log_prob += log_prob
                total_tokens += 1
        
        # Compute perplexity
        avg_log_prob = total_log_prob / total_tokens
        perplexity = np.exp(-avg_log_prob)
        
        return perplexity
    
    def generate_sample(self, prompt: str, max_length: int = 20, temperature: float = 1.0) -> str:
        """Generate text from a prompt."""
        if self.model is None:
            raise ValueError("Must train model first")
        
        # Encode prompt
        prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        
        # Generate continuation
        stop_tokens = [self.tokenizer.word_to_id[self.tokenizer.END_TOKEN]]
        generated_tokens = self.model.generate_text(
            prompt_tokens=prompt_tokens,
            max_length=max_length,
            temperature=temperature,
            stop_tokens=stop_tokens,
        )
        
        # Decode back to text
        generated_text = self.tokenizer.decode(generated_tokens)
        
        return generated_text
    
    def run_full_example(self, texts: List[str]) -> dict:
        """Run the complete text prediction example."""
        print("=" * 60)
        print("HAM Text Prediction Example")
        print("=" * 60)
        
        # Prepare data
        sequences = self.prepare_data(texts, max_seq_len=24)
        
        # Train model
        train_results = self.train()
        
        # Evaluate perplexity
        perplexity = self.evaluate_perplexity()
        
        # Generate some samples
        print("\nGenerating text samples:")
        sample_prompts = ["the", "a cat", "hello"]
        samples = []
        
        for prompt in sample_prompts:
            try:
                generated = self.generate_sample(prompt, max_length=15, temperature=0.8)
                samples.append((prompt, generated))
                print(f"  '{prompt}' → '{generated}'")
            except Exception as e:
                print(f"  Error generating from '{prompt}': {e}")
        
        results = {
            'training': train_results,
            'perplexity': perplexity,
            'samples': samples,
            'config': {
                'vocab_size': self.vocab_size,
                'embed_dim': self.embed_dim,
                'num_nodes': self.num_nodes,
                'state_dim': self.state_dim,
            }
        }
        
        print(f"\nResults:")
        print(f"  Perplexity: {perplexity:.2f}")
        print(f"  Vocabulary size: {self.tokenizer.vocab_size}")
        print(f"  Training sequences: {len(sequences)}")
        
        return results


def create_sample_corpus() -> List[str]:
    """Create a small sample corpus for demonstration."""
    return [
        "the cat sat on the mat",
        "the dog ran in the park",
        "a cat likes to sleep",
        "the dog likes to run",
        "cats and dogs are pets",
        "the sun is bright today",
        "birds fly in the sky",
        "fish swim in the water",
        "the cat chased the mouse",
        "dogs bark at strangers",
        "the weather is nice",
        "children play in the garden",
        "books contain many stories",
        "music makes people happy",
        "flowers bloom in spring",
        "trees grow tall and strong",
        "rain falls from the clouds",
        "stars shine at night",
        "the moon is round",
        "food tastes good when fresh",
    ]


def main():
    """Run the text prediction example."""
    # Create sample corpus
    texts = create_sample_corpus()
    
    # Run example
    example = TextPredictionExample(
        vocab_size=200,
        embed_dim=24,
        num_nodes=30,
        state_dim=4,
        seed=42,
    )
    
    results = example.run_full_example(texts)
    return results


if __name__ == "__main__":
    main()
