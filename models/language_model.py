"""
Bengali Language Model - Transformer from scratch.
No pretrained weights. Train entirely on your own data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import json
import os


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, T, C = x.shape
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scale = math.sqrt(self.d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.W_o(out)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ff(self.ln2(x))
        return x


class BengaliLM(nn.Module):
    """
    Decoder-only Transformer Language Model for Bengali.
    Configurable size — train from scratch on your own data.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        vocab_size = config['vocab_size']
        d_model = config['d_model']
        n_heads = config['n_heads']
        n_layers = config['n_layers']
        d_ff = config.get('d_ff', d_model * 4)
        max_seq_len = config.get('max_seq_len', 512)
        dropout = config.get('dropout', 0.1)

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.token_emb.weight = self.lm_head.weight

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=device).unsqueeze(0))
        x = self.drop(tok + pos)

        mask = torch.tril(torch.ones(T, T, device=device)).unsqueeze(0).unsqueeze(0)

        for block in self.blocks:
            x = block(x, mask)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int = 50, top_p: float = 0.9):
        max_seq = self.config.get('max_seq_len', 512)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -max_seq:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)

            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative - sorted_probs > top_p
                sorted_probs[remove] = 0
                sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                next_token = torch.multinomial(sorted_probs, num_samples=1)
                next_token = sorted_idx.gather(-1, next_token)
            else:
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)

        return idx

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'config': self.config,
            'state_dict': self.state_dict(),
        }, path)
        print(f"[Model] Saved → {path}")

    @classmethod
    def load(cls, path: str, device='cpu'):
        ckpt = torch.load(path, map_location=device)
        model = cls(ckpt['config'])
        model.load_state_dict(ckpt['state_dict'])
        model.eval()
        return model


# Default model configs (size presets)
MODEL_CONFIGS = {
    'nano': {
        'vocab_size': 8000, 'd_model': 128, 'n_heads': 4,
        'n_layers': 4, 'd_ff': 512, 'max_seq_len': 256, 'dropout': 0.1
    },
    'small': {
        'vocab_size': 16000, 'd_model': 256, 'n_heads': 8,
        'n_layers': 6, 'd_ff': 1024, 'max_seq_len': 512, 'dropout': 0.1
    },
    'medium': {
        'vocab_size': 32000, 'd_model': 512, 'n_heads': 8,
        'n_layers': 8, 'd_ff': 2048, 'max_seq_len': 512, 'dropout': 0.1
    },
    'large': {
        'vocab_size': 50000, 'd_model': 768, 'n_heads': 12,
        'n_layers': 12, 'd_ff': 3072, 'max_seq_len': 1024, 'dropout': 0.1
    },
}
