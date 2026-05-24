"""
RWKV Model Implementation
--------------------------
RWKV = Receptance Weighted Key Value
Combines RNN efficiency + Transformer parallelism.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RWKVConfig:
    """Configuration for the RWKV model."""
    def __init__(
        self,
        vocab_size: int = 256,
        n_embd: int = 128,
        n_layer: int = 4,
        ctx_len: int = 256,
        dropout: float = 0.1,
    ):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.ctx_len = ctx_len
        self.dropout = dropout


class TimeMix(nn.Module):
    """
    RWKV Time-Mixing block.
    Replaces self-attention with a recurrent WKV mechanism.
    """
    def __init__(self, config: RWKVConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        n_embd = config.n_embd

        # Learnable time decay & bonus
        self.time_decay = nn.Parameter(torch.ones(n_embd))
        self.time_first = nn.Parameter(torch.ones(n_embd) * math.log(0.3))

        # Token shift mixing ratios
        self.time_mix_k = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.time_mix_v = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.time_mix_r = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)

        self.key   = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.output = nn.Linear(n_embd, n_embd, bias=False)

        self.ln = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Token shift: mix current token with previous token
        xx = F.pad(x, (0, 0, 1, -1))  # shift right by 1

        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xv = x * self.time_mix_v + xx * (1 - self.time_mix_v)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)

        k = self.key(xk)
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))

        # WKV: simplified time-weighted attention
        w = -torch.exp(self.time_decay)  # (C,) negative = decay
        u = self.time_first              # (C,) bonus for current token

        # Compute WKV sequentially (simple, readable version)
        wkv = self._wkv(w, u, k, v, B, T, C)

        out = r * wkv
        return self.output(out)

    def _wkv(self, w, u, k, v, B, T, C):
        """Compute WKV (Weighted Key-Value) recurrence."""
        # w: (C,), u: (C,), k: (B,T,C), v: (B,T,C)
        out = torch.zeros(B, T, C, device=k.device, dtype=k.dtype)
        # State: numerator and denominator
        num = torch.zeros(B, C, device=k.device, dtype=k.dtype)
        den = torch.zeros(B, C, device=k.device, dtype=k.dtype)

        for t in range(T):
            kt = k[:, t, :]   # (B, C)
            vt = v[:, t, :]   # (B, C)

            # Current token bonus
            q = torch.maximum(u + kt, torch.tensor(-1e38))
            e1 = torch.exp(q)

            # Previous state
            q2 = torch.maximum(w + torch.zeros_like(kt), torch.tensor(-1e38))
            e2 = torch.exp(q2)

            # Numerator & denominator update
            num_new = e2 * num + e1 * vt
            den_new = e2 * den + e1

            out[:, t, :] = num_new / (den_new + 1e-8)

            # Decay previous state
            num = torch.exp(w) * num + torch.exp(kt) * vt
            den = torch.exp(w) * den + torch.exp(kt)

        return out


class ChannelMix(nn.Module):
    """
    RWKV Channel-Mixing block.
    Replaces FFN with a gated structure using token shift.
    """
    def __init__(self, config: RWKVConfig):
        super().__init__()
        n_embd = config.n_embd
        hidden = n_embd * 4

        self.time_mix_k = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.time_mix_r = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)

        self.key     = nn.Linear(n_embd, hidden, bias=False)
        self.value   = nn.Linear(hidden, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xx = F.pad(x, (0, 0, 1, -1))  # token shift

        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)

        k = torch.square(torch.relu(self.key(xk)))  # squared ReLU
        v = self.value(k)
        r = torch.sigmoid(self.receptance(xr))

        return r * v


class RWKVBlock(nn.Module):
    """Single RWKV block = TimeMix + ChannelMix with residual connections."""
    def __init__(self, config: RWKVConfig, layer_id: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.time_mix    = TimeMix(config, layer_id)
        self.channel_mix = ChannelMix(config)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.time_mix(self.ln1(x)))
        x = x + self.drop(self.channel_mix(self.ln2(x)))
        return x


class RWKVLanguageModel(nn.Module):
    """
    Full RWKV Language Model.
    Input  : token indices (B, T)
    Output : logits        (B, T, vocab_size)
    """
    def __init__(self, config: RWKVConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList(
            [RWKVBlock(config, i) for i in range(config.n_layer)]
        )
        self.ln_out = nn.LayerNorm(config.n_embd)
        self.head   = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying
        self.head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_out(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1)
            )
        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        """Auto-regressive text generation."""
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                idx_cond = idx[:, -self.config.ctx_len:]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :] / temperature
                probs  = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                idx = torch.cat([idx, next_tok], dim=1)
        return idx

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
