"""
Unit tests for RWKV project
"""

import torch
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rwkv_model import RWKVLanguageModel, RWKVConfig
from src.dataset import CharTokenizer, TextDataset


# ── Fixtures ──────────────────────────────────────────────────────────────────
SAMPLE_TEXT = "hello world! this is a simple rwkv test. " * 50

@pytest.fixture
def tokenizer():
    return CharTokenizer(SAMPLE_TEXT)

@pytest.fixture
def config(tokenizer):
    return RWKVConfig(
        vocab_size=tokenizer.vocab_size,
        n_embd=32,
        n_layer=2,
        ctx_len=16,
        dropout=0.0,
    )

@pytest.fixture
def model(config):
    return RWKVLanguageModel(config)


# ── Tokenizer tests ───────────────────────────────────────────────────────────
class TestTokenizer:
    def test_encode_decode_roundtrip(self, tokenizer):
        text = "hello"
        ids  = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text

    def test_vocab_size(self, tokenizer):
        assert tokenizer.vocab_size == len(tokenizer.vocab)

    def test_save_load(self, tokenizer, tmp_path):
        path = str(tmp_path / "tok.json")
        tokenizer.save(path)
        loaded = CharTokenizer.load(path)
        assert loaded.vocab_size == tokenizer.vocab_size
        assert loaded.encode("hello") == tokenizer.encode("hello")


# ── Dataset tests ─────────────────────────────────────────────────────────────
class TestDataset:
    def test_length(self, tokenizer):
        ds = TextDataset(SAMPLE_TEXT, tokenizer, ctx_len=16)
        assert len(ds) > 0

    def test_item_shapes(self, tokenizer):
        ds = TextDataset(SAMPLE_TEXT, tokenizer, ctx_len=16)
        x, y = ds[0]
        assert x.shape == (16,)
        assert y.shape == (16,)

    def test_target_is_shifted(self, tokenizer):
        ds = TextDataset(SAMPLE_TEXT, tokenizer, ctx_len=16)
        x, y = ds[0]
        # y[i] should equal x[i+1] for the overlapping part
        assert torch.all(x[1:] == y[:-1])


# ── Model tests ───────────────────────────────────────────────────────────────
class TestRWKVModel:
    def test_forward_shape(self, model, config):
        B, T = 2, config.ctx_len
        idx = torch.randint(0, config.vocab_size, (B, T))
        logits, loss = model(idx)
        assert logits.shape == (B, T, config.vocab_size)
        assert loss is None

    def test_forward_with_loss(self, model, config):
        B, T = 2, config.ctx_len
        idx = torch.randint(0, config.vocab_size, (B, T))
        tgt = torch.randint(0, config.vocab_size, (B, T))
        _, loss = model(idx, tgt)
        assert loss is not None
        assert loss.item() > 0

    def test_generate(self, model, config):
        idx = torch.zeros(1, 4, dtype=torch.long)
        out = model.generate(idx, max_new_tokens=10, temperature=1.0)
        assert out.shape == (1, 14)

    def test_param_count(self, model):
        assert model.count_params() > 0

    def test_weight_tying(self, model):
        assert model.embedding.weight.data_ptr() == model.head.weight.data_ptr()
