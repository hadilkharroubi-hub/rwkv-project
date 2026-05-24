"""
Dataset & Tokenizer utilities for RWKV
"""

import torch
from torch.utils.data import Dataset


class CharTokenizer:
    def __init__(self, text):
        chars          = sorted(set(text))
        self.vocab     = chars
        self.vocab_size = len(chars)
        self.stoi      = {c: i for i, c in enumerate(chars)}
        self.itos      = {i: c for i, c in enumerate(chars)}

    def encode(self, text):
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids):
        return "".join(self.itos.get(i, "?") for i in ids)

    def save(self, path):
        import json
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "stoi": self.stoi, "itos": self.itos}, f)

    @classmethod
    def load(cls, path):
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
    def __init__(self, text, tokenizer, ctx_len):
        self.ctx_len   = ctx_len
        self.tokenizer = tokenizer
        data           = tokenizer.encode(text)
        self.data      = torch.tensor(data, dtype=torch.long)

    def __len__(self):
        return max(0, len(self.data) - self.ctx_len - 1)

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.ctx_len + 1]
        return chunk[:-1], chunk[1:]


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def train_val_split(text, val_ratio=0.1):
    split = int(len(text) * (1 - val_ratio))
    return text[:split], text[split:]