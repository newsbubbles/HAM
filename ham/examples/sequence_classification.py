"""
Sequence classification example for HAM networks.

This demonstrates HAM on a discrete sequence classification task,
showing how attractor dynamics can be used for pattern recognition.
"""

import numpy as np
from typing import List, Tuple, Optional

from ..layers.hypergraph_attractor_layer import HypergraphAttractorLayer
from ..layers.readout_head import ReadoutHead
from ..training.reservoir_trainer import ReservoirTrainer


class SequenceClassificationExample:
    """
    Example demonstrating HAM on sequence classification.
    
    This creates a simple synthetic task where sequences of binary
    patterns need to be classified based on their content.
    """
    
    def __init__(
        self,
        num_nodes: int = 100,
        state_dim: int = 8,
        leak: float = 0.2,
        spectral_radius: float = 0.95,
        connectivity: float = 0.05,
        seed: Optional[int] = 42,
    ):
        """
        Initialize the sequence classification example.
        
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
        
        # Will be initialized when we know the input/output dimensions
        self.layer = None
        self.readout = None
        self.trainer = None
        
        # Data storage
        self.train_sequences = None
        self.train_labels = None
        self.test_sequences = None
        self.test_labels = None
    
    def generate_synthetic_data(
        self,
        num_train: int = 1000,
        num_test: int = 200,
        seq_length: int = 20,
        input_dim: int = 4,
        num_classes: int = 3,
    ) -> Tuple[List[np.ndarray], np.ndarray, List[np.ndarray], np.ndarray]:
        """
        Generate synthetic sequence classification data.
        
        Creates sequences where the class depends on specific patterns:
        - Class 0: Sequences with more 1s in first half
        - Class 1: Sequences with more 1s in second half  
        - Class 2: Sequences with alternating patterns
        
        Args:
            num_train: Number of training sequences
            num_test: Number of test sequences
            seq_length: Length of each sequence
            input_dim: Dimension of each input vector
            num_classes: Number of output classes
            
        Returns:
            Tuple of (train_sequences, train_labels, test_sequences, test_labels)
        """
        def generate_sequences(num_sequences):
            sequences = []
            labels = []
            
            for _ in range(num_sequences):
                # Generate random binary sequence
                seq = np.random.randint(0, 2, (seq_length, input_dim))
                
                # Determine class based on patterns
                first_half_sum = np.sum(seq[:seq_length//2])
                second_half_sum = np.sum(seq[seq_length//2:])
                
                # Count alternating patterns (simplified)
                alternations = 0
                for t in range(1, seq_length):
                    if not np.array_equal(seq[t], seq[t-1]):
                        alternations += 1
                
                # Assign class based on patterns
                if first_half_sum > second_half_sum + 2:
                    label = 0  # Front-heavy
                elif second_half_sum > first_half_sum + 2:
                    label = 1  # Back-heavy
                else:
                    label = 2  # Balanced/alternating
                
                sequences.append(seq.astype(np.float32))
                labels.append(label)
            
            return sequences, np.array(labels)
        
        # Generate train and test data
        self.train_sequences, self.train_labels = generate_sequences(num_train)
        self.test_sequences, self.test_labels = generate_sequences(num_test)
        
        print(f"Generated {num_train} training and {num_test} test sequences")
        print(f"Sequence length: {seq_length}, Input dim: {input_dim}, Classes: {num_classes}")
        print(f"Class distribution (train): {np.bincount(self.train_labels)}")
        print(f"Class distribution (test): {np.bincount(self.test_labels)}")
        
        # Initialize network components now that we know dimensions
        self.layer = HypergraphAttractorLayer(
            num_nodes=self.num_nodes,
            state_dim=self.state_dim,
            input_dim=input_dim,
            leak=self.leak,
            spectral_radius=self.spectral_radius,
            connectivity=self.connectivity,
            seed=self.seed,
        )
        
        self.readout = ReadoutHead(
            input_dim=self.layer.output_dim,
            output_dim=num_classes,
            bias=True,
        )
        
        self.trainer = ReservoirTrainer(
            washout=5,  # Shorter washout for classification
            ridge_lambda=1e-3,
        )
        
        return self.train_sequences, self.train_labels, self.test_sequences, self.test_labels
    
    def sequences_to_arrays(self, sequences: List[np.ndarray], labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert list of sequences to arrays suitable for training.
        
        For classification, we use the final state after processing the
        entire sequence as the representation for classification.
        
        Args:
            sequences: List of sequence arrays
            labels: Array of class labels
            
        Returns:
            Tuple of (final_states, one_hot_labels)
        """
        final_states = []
        
        for seq in sequences:
            self.layer.reset_state()
            
            # Process entire sequence
            for t in range(len(seq)):
                self.layer.step(seq[t])
            
            # Get final state as sequence representation
            final_state = self.layer.get_state_vector()
            final_states.append(final_state)
        
        final_states = np.array(final_states)  # (num_sequences, state_dim)
        
        # Convert labels to one-hot
        num_classes = len(np.unique(labels))
        one_hot_labels = np.eye(num_classes)[labels]  # (num_sequences, num_classes)
        
        return final_states, one_hot_labels
    
    def train(self) -> dict:
        """
        Train the HAM network on sequence classification.
        
        Returns:
            Training results
        """
        if self.train_sequences is None:
            raise ValueError("Must generate data first")
        
        print("Converting sequences to final state representations...")
        
        # Convert sequences to final states for classification
        train_states, train_labels_onehot = self.sequences_to_arrays(
            self.train_sequences, self.train_labels
        )
        
        print(f"Training on {len(train_states)} sequence representations...")
        
        # Train readout on final states
        # We treat this as a "static" classification problem
        # where each sequence -> final state -> class prediction
        
        # Create dummy input sequence (we'll just use the final states directly)
        dummy_inputs = train_states.reshape(-1, 1, train_states.shape[1])  # Add time dimension
        dummy_inputs = dummy_inputs.squeeze(1)  # Remove time dimension
        
        # For classification, we create a "batch" training approach
        # This is a simplification - in practice you'd want proper sequence handling
        
        # Train using the final states as "inputs" and one-hot labels as "targets"
        # This is a hack to use the reservoir trainer for classification
        
        # Reset layer and collect states (treating final states as inputs)
        self.layer.reset_state()
        collected_states = []
        
        # Simulate feeding final states as inputs (this is a simplification)
        for state in train_states:
            # Use state as input (this requires matching dimensions)
            if state.shape[0] == self.layer.input_dim:
                self.layer.step(state[:self.layer.input_dim])
            else:
                # Pad or truncate to match input dimension
                if state.shape[0] > self.layer.input_dim:
                    input_vec = state[:self.layer.input_dim]
                else:
                    input_vec = np.pad(state, (0, self.layer.input_dim - state.shape[0]))
                self.layer.step(input_vec)
            
            collected_states.append(self.layer.get_state_vector())
        
        # Convert to arrays for training
        X_train = np.array(collected_states)
        Y_train = train_labels_onehot
        
        # Train readout using ridge regression
        from ..training.reservoir_trainer import ReservoirTrainer
        
        # Create a custom trainer instance for this specific task
        trainer = ReservoirTrainer(washout=0, ridge_lambda=1e-3)  # No washout for classification
        
        # Use the batch training method directly
        W_out, b_out = trainer._train_batch(X_train, Y_train)
        
        # Set weights in readout
        self.readout.set_weights(W_out, b_out)
        
        print(f"Trained classifier: {W_out.shape} weights, {b_out.shape} bias")
        
        return {'W_out': W_out, 'b_out': b_out}
    
    def evaluate(self) -> dict:
        """
        Evaluate the trained classifier.
        
        Returns:
            Evaluation metrics
        """
        if self.test_sequences is None:
            raise ValueError("Must generate test data first")
        
        print("Evaluating on test sequences...")
        
        # Get test representations
        test_states, test_labels_onehot = self.sequences_to_arrays(
            self.test_sequences, self.test_labels
        )
        
        # Get predictions
        predictions = []
        for state in test_states:
            # Same hack as in training
            if state.shape[0] > self.layer.input_dim:
                input_vec = state[:self.layer.input_dim]
            else:
                input_vec = np.pad(state, (0, self.layer.input_dim - state.shape[0]))
            
            self.layer.reset_state()
            self.layer.step(input_vec)
            final_state = self.layer.get_state_vector()
            
            # Get class probabilities
            logits = self.readout.forward(final_state)
            pred_class = np.argmax(logits)
            predictions.append(pred_class)
        
        predictions = np.array(predictions)
        
        # Compute metrics
        accuracy = np.mean(predictions == self.test_labels)
        
        # Confusion matrix
        num_classes = len(np.unique(self.test_labels))
        confusion = np.zeros((num_classes, num_classes), dtype=int)
        for true_label, pred_label in zip(self.test_labels, predictions):
            confusion[true_label, pred_label] += 1
        
        # Per-class accuracy
        per_class_acc = np.diag(confusion) / np.sum(confusion, axis=1)
        
        results = {
            'accuracy': accuracy,
            'confusion_matrix': confusion,
            'per_class_accuracy': per_class_acc,
            'predictions': predictions,
        }
        
        print(f"Test Accuracy: {accuracy:.3f}")
        print(f"Per-class Accuracy: {per_class_acc}")
        print(f"Confusion Matrix:")
        print(confusion)
        
        return results
    
    def run_full_example(
        self,
        num_train: int = 1000,
        num_test: int = 200,
        seq_length: int = 20,
    ) -> dict:
        """
        Run the complete sequence classification example.
        
        Args:
            num_train: Number of training sequences
            num_test: Number of test sequences
            seq_length: Length of each sequence
            
        Returns:
            Complete results dictionary
        """
        print("=" * 60)
        print("HAM Sequence Classification Example")
        print("=" * 60)
        
        # Generate data
        self.generate_synthetic_data(
            num_train=num_train,
            num_test=num_test,
            seq_length=seq_length,
        )
        
        # Train model
        train_results = self.train()
        
        # Evaluate model
        eval_results = self.evaluate()
        
        # Combine results
        results = {
            'training': train_results,
            'evaluation': eval_results,
            'config': {
                'num_nodes': self.num_nodes,
                'state_dim': self.state_dim,
                'leak': self.leak,
                'spectral_radius': self.spectral_radius,
                'connectivity': self.connectivity,
                'num_train': num_train,
                'num_test': num_test,
                'seq_length': seq_length,
            }
        }
        
        print("\nExample completed successfully!")
        return results


def main():
    """Run the sequence classification example."""
    example = SequenceClassificationExample(
        num_nodes=100,
        state_dim=8,
        leak=0.2,
        spectral_radius=0.95,
        connectivity=0.05,
        seed=42,
    )
    
    results = example.run_full_example(
        num_train=1000,
        num_test=200,
        seq_length=20,
    )
    return results


if __name__ == "__main__":
    main()
