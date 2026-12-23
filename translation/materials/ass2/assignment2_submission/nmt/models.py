"""GRU/Bahdanau baseline and a compact MiniMind-style causal Transformer.

Conceptual references: Sean Robertson's PyTorch seq2seq tutorial and
jingyaogong/minimind (Apache-2.0). This standalone implementation omits
MoE, GQA, KV caching and Hugging Face dependencies, and exposes attention.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .data import BOS, EOS, PAD, SEP


class RNNTranslator(nn.Module):
    def __init__(self, vocab_size, hidden=256, dropout=0.1, **kwargs):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(hidden, hidden, batch_first=True)
        self.decoder = nn.GRU(hidden * 2, hidden, batch_first=True)
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.score = nn.Linear(hidden, 1)
        self.output = nn.Linear(hidden, vocab_size)

    def encode(self, src):
        lengths = src.ne(PAD).sum(1).cpu()
        # Pack valid tokens so trailing PAD does not change the final encoder state.
        packed = pack_padded_sequence(self.dropout(self.embedding(src)), lengths,
                                      batch_first=True, enforce_sorted=False)
        encoded, hidden = self.encoder(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=src.size(1))
        return encoded, hidden, self.key(encoded)

    def step(self, token, hidden, encoded, keys, mask):
        # Bahdanau attention uses the decoder state as query and encoder states as keys.
        scores = self.score(torch.tanh(self.query(hidden[-1]).unsqueeze(1) + keys)).squeeze(-1)
        weights = scores.masked_fill(~mask, float('-inf')).softmax(-1)  # Assign zero attention to PAD.
        context = torch.bmm(weights.unsqueeze(1), encoded)
        embedded = self.dropout(self.embedding(token)).unsqueeze(1)
        # Feed the previous token embedding and weighted source context into the GRU.
        output, hidden = self.decoder(torch.cat([embedded, context], dim=-1), hidden)
        return self.output(output[:, 0]), hidden, weights

    def forward(self, src, tgt):
        encoded, hidden, keys = self.encode(src)
        token = torch.full((src.size(0),), BOS, device=src.device, dtype=torch.long)
        logits = []
        for t in range(tgt.size(1)):
            scores, hidden, _ = self.step(token, hidden, encoded, keys, src.ne(PAD))
            logits.append(scores)
            token = tgt[:, t]  # Teacher forcing: use the reference token for the next training step.
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(self, src, max_new_tokens, capture=False):
        encoded, hidden, keys = self.encode(src)
        token = torch.full((src.size(0),), BOS, device=src.device, dtype=torch.long)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        generated, attention = [], []
        for _ in range(max_new_tokens):
            logits, hidden, weights = self.step(token, hidden, encoded, keys, src.ne(PAD))
            logits[:, [PAD, BOS, SEP]] = float('-inf')
            token = logits.argmax(-1)  # Greedy decoding feeds predictions into subsequent steps.
            token = torch.where(done, EOS, token)  # Keep finished sequences at EOS while others continue.
            generated.append(token)
            if capture:
                attention.append(weights)
            done |= token.eq(EOS)
            if done.all():
                break
        return torch.stack(generated, 1), [torch.stack(attention, 1)] if capture else []


class RMSNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x):
        # Compute RMS in float32 for mixed-precision stability.
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.weight


class CausalAttention(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, hidden // heads, dropout
        self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
        self.projection = nn.Linear(hidden, hidden, bias=False)
        self.register_buffer('frequency', 1 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)))

    def rotate(self, x):
        # RoPE rotates feature pairs in Q and K to encode position.
        angles = torch.outer(torch.arange(x.size(2), device=x.device).float(), self.frequency)
        cosine, sine = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack([even * cosine - odd * sine, even * sine + odd * cosine], -1).flatten(-2)

    def forward(self, x, valid, capture=False):
        b, t, h = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rotate(q), self.rotate(k)
        # Mask future positions and PAD keys; True means attention is allowed.
        allowed = torch.ones(t, t, device=x.device, dtype=torch.bool).tril()[None, None] & valid[:, None, None, :]
        weights = None
        if capture:
            # Expose weights for plots; otherwise use optimized PyTorch attention.
            scores = (q @ k.transpose(-1, -2)).float() / math.sqrt(self.head_dim)
            weights = scores.masked_fill(~allowed, float('-inf')).softmax(-1)
            output = weights.to(v.dtype) @ v
        else:
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed,
                        dropout_p=self.dropout if self.training else 0.0)
        return self.projection(output.transpose(1, 2).reshape(b, t, h)), weights


class TransformerBlock(nn.Module):
    def __init__(self, hidden, heads, dropout):
        super().__init__()
        intermediate = math.ceil(hidden * 8 / 3 / 64) * 64
        self.norm1, self.norm2 = RMSNorm(hidden), RMSNorm(hidden)
        self.attention = CausalAttention(hidden, heads, dropout)
        self.gate = nn.Linear(hidden, intermediate, bias=False)
        self.up = nn.Linear(hidden, intermediate, bias=False)
        self.down = nn.Linear(intermediate, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, valid, capture=False):
        # Apply pre-norm residual blocks with a SwiGLU feed-forward layer.
        attended, weights = self.attention(self.norm1(x), valid, capture)
        x = x + self.dropout(attended)
        normalized = self.norm2(x)
        return x + self.dropout(self.down(F.silu(self.gate(normalized)) * self.up(normalized))), weights


class MiniTranslator(nn.Module):
    def __init__(self, vocab_size, hidden=256, layers=4, heads=4, dropout=0.1, **kwargs):
        super().__init__()
        if hidden % heads or (hidden // heads) % 2:
            raise ValueError('hidden / heads must be an even integer for RoPE.')
        self.embedding = nn.Embedding(vocab_size, hidden, padding_idx=PAD)
        self.blocks = nn.ModuleList([TransformerBlock(hidden, heads, dropout) for _ in range(layers)])
        self.norm = RMSNorm(hidden)
        self.output = nn.Linear(hidden, vocab_size, bias=False)
        self.output.weight = self.embedding.weight  # Tie input embeddings and output classifier weights.
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, ids, capture=False):
        x, attention = self.embedding(ids), []
        for block in self.blocks:
            x, weights = block(x, ids.ne(PAD), capture)
            if capture:
                attention.append(weights)
        return self.output(self.norm(x)), attention

    @torch.no_grad()
    def generate(self, src, max_new_tokens, capture=False):
        # Decode one prompt at a time, without reference translation tokens.
        if src.size(0) != 1:
            raise ValueError('Transformer generation currently supports batch size 1.')
        source = src[0][src[0].ne(PAD)].tolist()
        if source[-1] == EOS:
            source = source[:-1]
        ids = torch.tensor([[BOS] + source + [SEP]], device=src.device)  # Match the training prompt format.
        generated, rows = [], [[] for _ in self.blocks]
        for _ in range(max_new_tokens):
            logits, weights = self(ids, capture=capture)
            logits[:, -1, [PAD, BOS, SEP]] = float('-inf')
            token = logits[:, -1].argmax(-1)
            generated.append(token)
            if capture:
                # Average heads per layer and slice English keys without renormalizing.
                for layer, weight in enumerate(weights):
                    rows[layer].append(weight[:, :, -1, 1:1 + len(source)].mean(1))
            ids = torch.cat([ids, token[:, None]], dim=1)
            if token.item() == EOS:
                break
        return torch.stack(generated, 1), [torch.stack(r, 1) for r in rows] if capture else []


def build_model(config):
    cls = RNNTranslator if config['model'] == 'rnn' else MiniTranslator
    return cls(**config)
