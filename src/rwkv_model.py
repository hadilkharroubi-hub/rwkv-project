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
    def __init__(self, vocab_size=256, n_embd=128, n_layer=4, ctx_len=256, dropout=0.1):
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.ctx_len = ctx_len
        self.dropout = dropout


class TimeMix(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        self.layer_id = layer_id
        n_embd = config.n_embd

        self.time_decay  = nn.Parameter(torch.ones(n_embd))
        self.time_first  = nn.Parameter(torch.ones(n_embd) * math.log(0.3))
        self.time_mix_k  = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.time_mix_v  = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.time_mix_r  = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)

        self.key        = nn.Linear(n_embd, n_embd, bias=False)
        self.value      = nn.Linear(n_embd, n_embd, bias=False)
        self.receptance = nn.Linear(n_embd, n_embd, bias=False)
        self.output     = nn.Linear(n_embd, n_embd, bias=False)
        self.ln         = nn.LayerNorm(n_embd)

    def forward(self, x):
        B, T, C = x.shape
        xx = F.pad(x, (0, 0, 1, -1))

        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xv = x * self.time_mix_v + xx * (1 - self.time_mix_v)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)

        k = self.key(xk)
        v = self.value(xv)
        r = torch.sigmoid(self.receptance(xr))

        w = -torch.exp(self.time_decay)
        u = self.time_first
        wkv = self._wkv(w, u, k, v, B, T, C)

        return self.output(r * wkv)

    def _wkv(self, w, u, k, v, B, T, C):
        out = torch.zeros(B, T, C, device=k.device, dtype=k.dtype)
        num = torch.zeros(B, C, device=k.device, dtype=k.dtype)
        den = torch.zeros(B, C, device=k.device, dtype=k.dtype)

        for t in range(T):
            kt = k[:, t, :]
            vt = v[:, t, :]
            q  = torch.maximum(u + kt, torch.tensor(-1e38))
            e1 = torch.exp(q)
            num_new = torch.exp(w) * num + e1 * vt
            den_new = torch.exp(w) * den + e1
            out[:, t, :] = num_new / (den_new + 1e-8)
            num = torch.exp(w) * num + torch.exp(kt) * vt
            den = torch.exp(w) * den + torch.exp(kt)

        return out


class ChannelMix(nn.Module):
    def __init__(self, config):
        super().__init__()
        n_embd  = config.n_embd
        hidden  = n_embd * 4

        self.time_mix_k  = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.time_mix_r  = nn.Parameter(torch.ones(1, 1, n_embd) * 0.5)
        self.key         = nn.Linear(n_embd, hidden, bias=False)
        self.value       = nn.Linear(hidden, n_embd, bias=False)
        self.receptance  = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x):
        xx = F.pad(x, (0, 0, 1, -1))
        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)
        k  = torch.square(torch.relu(self.key(xk)))
        v  = self.value(k)
        r  = torch.sigmoid(self.receptance(xr))
        return r * v


class RWKVBlock(nn.Module):
    def __init__(self, config, layer_id):
        super().__init__()
        self.ln1         = nn.LayerNorm(config.n_embd)
        self.ln2         = nn.LayerNorm(config.n_embd)
        self.time_mix    = TimeMix(config, layer_id)
        self.channel_mix = ChannelMix(config)
        self.drop        = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.drop(self.time_mix(self.ln1(x)))
        x = x + self.drop(self.channel_mix(self.ln2(x)))
        return x


class RWKVLanguageModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config    = config
        self.embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks    = nn.ModuleList([RWKVBlock(config, i) for i in range(config.n_layer)])
        self.ln_out    = nn.LayerNorm(config.n_embd)
        self.head      = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        x      = self.embedding(idx)
        for block in self.blocks:
            x  = block(x)
        x      = self.ln_out(x)
        logits = self.head(x)
        loss   = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, self.config.vocab_size), targets.view(-1))
        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0):
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                idx_cond  = idx[:, -self.config.ctx_len:]
                logits, _ = self(idx_cond)
                logits    = logits[:, -1, :] / temperature
                probs     = F.softmax(logits, dim=-1)
                next_tok  = torch.multinomial(probs, num_samples=1)
                idx       = torch.cat([idx, next_tok], dim=1)
        return idx

    def count_params(self):
        return sum(p.numel() for p in self.parameters())