"""
Dataset & Tokenizer utilities for RWKV
---------------------------------------
Character-level tokenizer + sliding window dataset.
"""

import torch
from torch.utils.data import Dataset
from typing import Tuple


class CharTokenizer:
    """Simple character-level tokenizer."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab = chars
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for i, c in enumerate(chars)}

    def encode(self, text: str) -> list:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: list) -> str:
        return "".join(self.itos.get(i, "?") for i in ids)

    def save(self, path: str):
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "stoi": self.stoi, "itos": self.itos}, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        import json
        obj = cls.__new__(cls)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        obj.vocab      = data["vocab"]
        obj.vocab_size = len(obj.vocab)
        obj.stoi       = data["stoi"]
        obj.itos       = {int(k): v for k, v in data["itos"].items()}
        return obj


class TextDataset(Dataset):
    """
    Sliding-window character dataset.
    Each sample: (input[0:ctx_len], target[1:ctx_len+1])
    """

    def __init__(self, text: str, tokenizer: CharTokenizer, ctx_len: int):
        self.ctx_len   = ctx_len
        self.tokenizer = tokenizer
        data = tokenizer.encode(text)
        self.data = torch.tensor(data, dtype=torch.long)

    def __len__(self) -> int:
        return max(0, len(self.data) - self.ctx_len - 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.ctx_len + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def train_val_split(text: str, val_ratio: float = 0.1) -> Tuple[str, str]:
    split = int(len(text) * (1 - val_ratio))
    return text[:split], text[split:]
