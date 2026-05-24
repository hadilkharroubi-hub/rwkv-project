import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rwkv_model import RWKVLanguageModel, RWKVConfig
from src.dataset import CharTokenizer, TextDataset

SAMPLE = "hello world this is rwkv test " * 50

@pytest.fixture
def tokenizer():
    return CharTokenizer(SAMPLE)

@pytest.fixture
def config(tokenizer):
    return RWKVConfig(vocab_size=tokenizer.vocab_size, n_embd=32, n_layer=2, ctx_len=16, dropout=0.0)

@pytest.fixture
def model(config):
    return RWKVLanguageModel(config)

def test_encode_decode(tokenizer):
    assert tokenizer.decode(tokenizer.encode("hello")) == "hello"

def test_dataset(tokenizer):
    ds = TextDataset(SAMPLE, tokenizer, ctx_len=16)
    x, y = ds[0]
    assert x.shape == (16,) and y.shape == (16,)

def test_forward(model, config):
    idx = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    logits, _ = model(idx)
    assert logits.shape == (2, config.ctx_len, config.vocab_size)

def test_loss(model, config):
    idx = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    tgt = torch.randint(0, config.vocab_size, (2, config.ctx_len))
    _, loss = model(idx, tgt)
    assert loss.item() > 0

def test_generate(model):
    idx = torch.zeros(1, 4, dtype=torch.long)
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape[1] == 9