"""Script to create a small sample dataset for quick testing."""
import os

text = """
The quick brown fox jumps over the lazy dog.
Deep learning is a subset of machine learning based on artificial neural networks.
RWKV combines the best of RNNs and Transformers: it is parallelizable during training
and has constant memory usage during inference.
The architecture uses time-mixing and channel-mixing blocks instead of attention.
Natural language processing tasks include translation, summarization, and generation.
Mathematics is the language of the universe.
Science advances one experiment at a time.
""" * 200  # repeat to get enough data

os.makedirs("data", exist_ok=True)
with open("data/input.txt", "w", encoding="utf-8") as f:
    f.write(text.strip())

print(f"Created data/input.txt ({len(text):,} characters)")
