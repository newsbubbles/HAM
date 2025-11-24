# Text Prediction Scaling Implementation Plan

## Overview
Scale HAM text prediction from toy examples (20 sentences) to substantial corpora, starting with Emily Dickinson poetry corpus for its distinctive linguistic patterns.

## Current State
- Demo: 20 sentences, 72 words, Perplexity 186.02
- Limited by tiny corpus size
- Need scalable corpus processing and training pipeline

## Implementation Strategy

### Core Module: `ham/text/corpus_processor.py`

```python
from pathlib import Path
from typing import List, Dict, Optional, Iterator
from dataclasses import dataclass
import re
from collections import Counter

@dataclass
class CorpusConfig:
    min_sequence_length: int = 5
    max_sequence_length: int = 50
    vocab_size: int = 5000
    min_word_freq: int = 2
    preserve_case: bool = True
    preserve_punctuation: bool = True
    sentence_boundary_token: str = "<EOS>"
    unknown_token: str = "<UNK>"

class CorpusProcessor:
    def __init__(self, config: CorpusConfig):
        self.config = config
        self.vocabulary = None
        self.word_to_id = None
        self.id_to_word = None
        self.corpus_stats = None
    
    def process_corpus_directory(self, corpus_path: Path) -> List[List[int]]:
        """Process all text files in directory into tokenized sequences"""
        
    def process_single_file(self, file_path: Path) -> List[str]:
        """Process single text file into sentences"""
        
    def build_vocabulary(self, texts: List[str]) -> Dict[str, int]:
        """Build vocabulary from corpus with frequency filtering"""
        
    def tokenize_sequence(self, text: str) -> List[int]:
        """Convert text to token IDs"""
        
    def create_training_sequences(self, tokenized_texts: List[List[int]]) -> Iterator[List[int]]:
        """Generate training sequences with sliding window"""
```

### Enhanced Text Example: `ham/examples/large_text_prediction.py`

```python
from pathlib import Path
from typing import Optional
import numpy as np
from ham.text.corpus_processor import CorpusProcessor, CorpusConfig
from ham.core.ham_stack import AttractorStack
from ham.training.reservoir_trainer import ReservoirTrainer
from ham.embeddings.token_embedder import TokenEmbedder
from ham.heads.language_head import LanguageHead

class LargeTextPredictionExample:
    def __init__(
        self,
        corpus_path: Path,
        vocab_size: int = 5000,
        embed_dim: int = 64,
        num_nodes: int = 100,
        state_dim: int = 8,
        num_layers: int = 2,
        corpus_config: Optional[CorpusConfig] = None,
        seed: Optional[int] = None
    ):
        self.corpus_path = corpus_path
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.num_layers = num_layers
        self.seed = seed
        
        # Initialize corpus processor
        self.corpus_config = corpus_config or CorpusConfig(vocab_size=vocab_size)
        self.corpus_processor = CorpusProcessor(self.corpus_config)
        
        # Initialize components
        self.embedder = None
        self.ham_stack = None
        self.language_head = None
        self.trainer = None
    
    def load_and_process_corpus(self) -> tuple:
        """Load corpus from directory and process into training data"""
        print(f"Processing corpus from: {self.corpus_path}")
        
        # Process all text files in directory
        training_sequences = self.corpus_processor.process_corpus_directory(self.corpus_path)
        
        print(f"Corpus Statistics:")
        print(f"  Total sequences: {len(training_sequences)}")
        print(f"  Vocabulary size: {len(self.corpus_processor.vocabulary)}")
        print(f"  Average sequence length: {np.mean([len(seq) for seq in training_sequences]):.1f}")
        
        return training_sequences, self.corpus_processor.vocabulary
    
    def create_ham_architecture(self, vocab_size: int):
        """Create HAM architecture for large-scale text prediction"""
        # Token embedder
        self.embedder = TokenEmbedder(
            vocab_size=vocab_size,
            embed_dim=self.embed_dim,
            seed=self.seed
        )
        
        # HAM attractor stack
        self.ham_stack = AttractorStack(
            num_layers=self.num_layers,
            nodes_per_layer=self.num_nodes,
            state_dim=self.state_dim,
            input_dim=self.embed_dim,
            seed=self.seed
        )
        
        # Language modeling head
        ham_output_dim = self.ham_stack.get_output_dimension()
        self.language_head = LanguageHead(
            input_dim=ham_output_dim,
            vocab_size=vocab_size,
            seed=self.seed
        )
        
        # Reservoir trainer
        self.trainer = ReservoirTrainer(
            washout_steps=100,  # Longer washout for complex text
            ridge_alpha=1e-4
        )
    
    def train_on_corpus(self, training_sequences: List[List[int]], batch_size: int = 32):
        """Train HAM on large corpus with batched processing"""
        print(f"Training HAM on {len(training_sequences)} sequences...")
        
        # Collect states in batches to manage memory
        all_states = []
        all_targets = []
        
        for batch_start in range(0, len(training_sequences), batch_size):
            batch_end = min(batch_start + batch_size, len(training_sequences))
            batch_sequences = training_sequences[batch_start:batch_end]
            
            print(f"Processing batch {batch_start//batch_size + 1}/{(len(training_sequences)-1)//batch_size + 1}")
            
            batch_states, batch_targets = self._process_batch(batch_sequences)
            all_states.extend(batch_states)
            all_targets.extend(batch_targets)
        
        # Train readout on collected states
        print(f"Training readout on {len(all_states)} token predictions...")
        X = np.array(all_states)
        y = np.array(all_targets)
        
        self.trainer.train(X, y)
        self.language_head.set_weights(self.trainer.get_weights(), self.trainer.get_bias())
        
        print("Training completed!")
    
    def _process_batch(self, sequences: List[List[int]]) -> tuple:
        """Process a batch of sequences through HAM to collect states"""
        batch_states = []
        batch_targets = []
        
        for sequence in sequences:
            if len(sequence) < 2:  # Need at least input + target
                continue
                
            # Reset HAM state for new sequence
            self.ham_stack.reset_state()
            
            # Process sequence and collect states
            for i in range(len(sequence) - 1):
                # Embed current token
                token_embedding = self.embedder.embed_token(sequence[i])
                
                # Process through HAM
                ham_state = self.ham_stack.forward(token_embedding)
                
                # Skip washout period
                if i >= self.trainer.washout_steps:
                    batch_states.append(ham_state.copy())
                    batch_targets.append(sequence[i + 1])  # Next token prediction
        
        return batch_states, batch_targets
    
    def evaluate_perplexity(self, test_sequences: List[List[int]]) -> float:
        """Evaluate model perplexity on test sequences"""
        total_log_likelihood = 0.0
        total_tokens = 0
        
        for sequence in test_sequences:
            if len(sequence) < 2:
                continue
                
            self.ham_stack.reset_state()
            
            for i in range(len(sequence) - 1):
                token_embedding = self.embedder.embed_token(sequence[i])
                ham_state = self.ham_stack.forward(token_embedding)
                
                # Predict next token
                logits = self.language_head.forward(ham_state)
                probabilities = np.exp(logits) / np.sum(np.exp(logits))  # Softmax
                
                target_token = sequence[i + 1]
                token_prob = probabilities[target_token]
                
                total_log_likelihood += np.log(max(token_prob, 1e-10))  # Avoid log(0)
                total_tokens += 1
        
        perplexity = np.exp(-total_log_likelihood / total_tokens)
        return perplexity
    
    def generate_text(self, seed_text: str, max_length: int = 50) -> str:
        """Generate text starting from seed"""
        # Tokenize seed
        seed_tokens = self.corpus_processor.tokenize_sequence(seed_text)
        if not seed_tokens:
            seed_tokens = [0]  # Start with unknown token
        
        self.ham_stack.reset_state()
        generated_tokens = seed_tokens.copy()
        
        # Prime the model with seed
        for token in seed_tokens:
            token_embedding = self.embedder.embed_token(token)
            self.ham_stack.forward(token_embedding)
        
        # Generate new tokens
        for _ in range(max_length):
            # Get current state
            current_state = self.ham_stack.get_state()
            
            # Predict next token
            logits = self.language_head.forward(current_state)
            probabilities = np.exp(logits) / np.sum(np.exp(logits))
            
            # Sample next token (with temperature for creativity)
            next_token = np.random.choice(len(probabilities), p=probabilities)
            generated_tokens.append(next_token)
            
            # Feed back into model
            token_embedding = self.embedder.embed_token(next_token)
            self.ham_stack.forward(token_embedding)
            
            # Stop at end-of-sequence token
            if next_token == self.corpus_processor.word_to_id.get(self.corpus_config.sentence_boundary_token, -1):
                break
        
        # Convert back to text
        generated_text = " ".join([
            self.corpus_processor.id_to_word.get(token, self.corpus_config.unknown_token)
            for token in generated_tokens
        ])
        
        return generated_text
    
    def run_full_example(self) -> Dict:
        """Run complete large-scale text prediction example"""
        # Load and process corpus
        training_sequences, vocabulary = self.load_and_process_corpus()
        
        # Split into train/test
        split_idx = int(0.9 * len(training_sequences))
        train_sequences = training_sequences[:split_idx]
        test_sequences = training_sequences[split_idx:]
        
        # Create architecture
        self.create_ham_architecture(len(vocabulary))
        
        # Train model
        self.train_on_corpus(train_sequences)
        
        # Evaluate
        perplexity = self.evaluate_perplexity(test_sequences)
        
        # Generate samples
        sample_generations = []
        for seed in ["the", "i", "love", "death", "nature"]:
            generated = self.generate_text(seed, max_length=20)
            sample_generations.append(f"'{seed}' → '{generated}'")
        
        results = {
            "perplexity": perplexity,
            "vocabulary_size": len(vocabulary),
            "training_sequences": len(train_sequences),
            "test_sequences": len(test_sequences),
            "sample_generations": sample_generations
        }
        
        return results
```

### Emily Dickinson Corpus Integration

#### Corpus Preparation Script: `scripts/prepare_dickinson_corpus.py`

```python
#!/usr/bin/env python3
"""
Prepare Emily Dickinson poetry corpus for HAM training.
"""

import requests
from pathlib import Path
import re
from typing import List

def download_dickinson_poems() -> str:
    """Download Emily Dickinson poems from Project Gutenberg"""
    url = "https://www.gutenberg.org/files/12242/12242-0.txt"
    response = requests.get(url)
    return response.text

def clean_and_split_poems(text: str) -> List[str]:
    """Clean text and split into individual poems"""
    # Remove Project Gutenberg header/footer
    start_marker = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end_marker = "*** END OF THE PROJECT GUTENBERG EBOOK"
    
    start_idx = text.find(start_marker)
    end_idx = text.find(end_marker)
    
    if start_idx != -1 and end_idx != -1:
        text = text[start_idx:end_idx]
    
    # Split into poems (usually separated by double newlines)
    poems = re.split(r'\n\s*\n', text)
    
    cleaned_poems = []
    for poem in poems:
        # Clean up whitespace and remove very short fragments
        cleaned = re.sub(r'\s+', ' ', poem.strip())
        if len(cleaned) > 50 and len(cleaned.split()) > 10:  # Minimum poem length
            cleaned_poems.append(cleaned)
    
    return cleaned_poems

def save_corpus(poems: List[str], output_dir: Path):
    """Save poems to individual files"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, poem in enumerate(poems):
        poem_file = output_dir / f"poem_{i:03d}.txt"
        poem_file.write_text(poem, encoding='utf-8')
    
    print(f"Saved {len(poems)} poems to {output_dir}")

def main():
    # Download and process
    print("Downloading Emily Dickinson corpus...")
    text = download_dickinson_poems()
    
    print("Processing poems...")
    poems = clean_and_split_poems(text)
    
    # Save to corpus directory
    corpus_dir = Path("data/corpora/dickinson")
    save_corpus(poems, corpus_dir)
    
    print(f"Corpus preparation complete: {len(poems)} poems ready for training")

if __name__ == "__main__":
    main()
```

### Integration with Existing Demo

#### Enhanced Demo Script: `demo_large_text.py`

```python
#!/usr/bin/env python3
"""
Demo script for HAM large-scale text prediction.
"""

import sys
from pathlib import Path
sys.path.append('.')

from ham.examples.large_text_prediction import LargeTextPredictionExample
from ham.text.corpus_processor import CorpusConfig

def main():
    print("HAM Large-Scale Text Prediction Demo")
    print("====================================\n")
    
    # Check for corpus directory
    corpus_path = Path("data/corpora/dickinson")
    if not corpus_path.exists():
        print(f"Corpus not found at {corpus_path}")
        print("Please run: python scripts/prepare_dickinson_corpus.py")
        return
    
    # Configure corpus processing
    corpus_config = CorpusConfig(
        vocab_size=2000,  # Reasonable for poetry
        min_sequence_length=5,
        max_sequence_length=100,  # Allow longer poems
        preserve_case=True,  # Important for poetry
        preserve_punctuation=True
    )
    
    # Create example
    example = LargeTextPredictionExample(
        corpus_path=corpus_path,
        vocab_size=2000,
        embed_dim=48,
        num_nodes=80,
        state_dim=6,
        num_layers=2,
        corpus_config=corpus_config,
        seed=42
    )
    
    # Run full example
    try:
        results = example.run_full_example()
        
        print("\nResults:")
        print(f"  Perplexity: {results['perplexity']:.2f}")
        print(f"  Vocabulary: {results['vocabulary_size']} words")
        print(f"  Training sequences: {results['training_sequences']}")
        print(f"  Test sequences: {results['test_sequences']}")
        
        print("\nSample generations:")
        for generation in results['sample_generations']:
            print(f"  {generation}")
            
    except Exception as e:
        print(f"Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
```

### Performance Optimizations

#### Memory Management
- Batch processing to avoid loading entire corpus into memory
- State collection in chunks
- Garbage collection between batches

#### Computational Efficiency
- Vectorized embedding lookups
- Efficient state concatenation
- Optional GPU acceleration hooks

### Expected Outcomes

#### Emily Dickinson Corpus
- ~400 poems, ~2000 unique words
- Expected perplexity: 20-50 (much better than 186)
- Distinctive poetic style learning
- Rich temporal patterns in verse structure

#### Scaling Metrics
- Training time: Linear with corpus size
- Memory usage: Controlled via batching
- Model quality: Improved with more data

### Future Corpus Extensions

#### Code Corpora
- Python standard library
- GitHub repositories
- Stack Overflow answers

#### Literature Corpora
- Project Gutenberg collections
- Poetry databases
- Technical documentation

#### Conversational Corpora
- Movie dialogues
- Chat logs
- Q&A datasets
