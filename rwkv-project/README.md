# RWKV Language Model — From Scratch

A clean, educational implementation of the **RWKV** architecture in PyTorch.

> **RWKV** (Receptance Weighted Key Value) is a novel architecture that combines  
> the parallelism of Transformers with the memory efficiency of RNNs.

---

## Architecture Overview

```
Input tokens
     │
     ▼
Embedding layer
     │
     ▼
┌─────────────────────┐
│   RWKV Block × N    │
│  ┌───────────────┐  │
│  │  Time-Mixing  │  │  ← replaces Self-Attention
│  └───────────────┘  │
│  ┌───────────────┐  │
│  │ Channel-Mixing│  │  ← replaces FFN
│  └───────────────┘  │
└─────────────────────┘
     │
     ▼
LayerNorm → Linear head
     │
     ▼
Logits (vocab_size)
```

### Key Concepts
| Component | Role |
|-----------|------|
| **Time-Mixing** | Weighted recurrence over time steps (replaces attention) |
| **Channel-Mixing** | Gated feed-forward with token shift (replaces MLP) |
| **Token Shift** | Mix current token with previous — gives temporal context |
| **WKV** | Weighted Key-Value recurrence — core of time mixing |

---

## Project Structure

```
rwkv-project/
├── src/
│   ├── __init__.py
│   ├── rwkv_model.py      # Model: TimeMix, ChannelMix, RWKVBlock, RWKVLanguageModel
│   └── dataset.py         # CharTokenizer + TextDataset
├── data/
│   └── create_sample_data.py
├── tests/
│   └── test_rwkv.py
├── train.py               # Training script
├── generate.py            # Text generation script
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/rwkv-project.git
cd rwkv-project

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Quick Start

### 1. Create sample data
```bash
python data/create_sample_data.py
```

### 2. Train the model
```bash
python train.py --data data/input.txt --epochs 30 --n_embd 128 --n_layer 4
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `data/input.txt` | Path to training text |
| `--epochs` | 20 | Number of training epochs |
| `--batch_size` | 16 | Batch size |
| `--ctx_len` | 128 | Context length |
| `--n_embd` | 128 | Embedding dimension |
| `--n_layer` | 4 | Number of RWKV blocks |
| `--lr` | 3e-4 | Learning rate |

### 3. Generate text
```bash
python generate.py --prompt "The " --tokens 300 --temperature 0.8
```

---

## Run Tests

```bash
pytest tests/ -v
```

---

## Example Output

After training for ~30 epochs on the sample data:

```
The quick brown fox jumps over the lazy dog.
Deep learning is a subset of machine learning...
RWKV combines the best of RNNs and Transformers...
```

---

## References

- [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048) — Peng et al., 2023
- [Official RWKV Repository](https://github.com/BlinkDL/RWKV-LM)

---

## License

MIT
