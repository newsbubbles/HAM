#!/usr/bin/env python3
"""
Test script for HAM text prediction capabilities.
"""

import sys
sys.path.append('.')

from ham.examples.text_prediction import TextPredictionExample, create_sample_corpus

def main():
    print("Testing HAM Text Prediction...")
    
    # Create sample corpus
    texts = create_sample_corpus()
    print(f"Sample corpus: {len(texts)} sentences")
    print("Examples:")
    for i, text in enumerate(texts[:3]):
        print(f"  {i+1}. {text}")
    
    # Run text prediction example
    example = TextPredictionExample(
        vocab_size=200,
        embed_dim=24,
        num_nodes=30,
        state_dim=4,
        seed=42,
    )
    
    try:
        results = example.run_full_example(texts)
        return results
    except Exception as e:
        print(f"Error during text prediction: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    main()
