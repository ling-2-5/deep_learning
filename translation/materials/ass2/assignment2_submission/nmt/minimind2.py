"""Dense MiniMind2, adapted from the pinned upstream version in third_party.

Preserves all pretrained parameter names and operations. Adds attention capture
and an explicit causal mask for cached decoding; requires only PyTorch.
"""
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab_size: int = 6400
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 1e6
    max_position_embeddings: int = 32768


class RMSNorm(nn.Module):
    def __init__(self, size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return self.weight * (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).type_as(x)


def rotary(x, cos, sin):
    # MiniMind2 uses split-half RoPE, not interleaved even/odd rotations.
    rotated = torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)
    return x * cos[None, None] + rotated * sin[None, None]


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads, self.kv_heads = c.num_attention_heads, c.num_key_value_heads
        self.dim = c.hidden_size // self.heads
        self.q_proj = nn.Linear(c.hidden_size, self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, self.kv_heads * self.dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, self.kv_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(c.hidden_size, c.hidden_size, bias=False)

    def forward(self, x, cos, sin, past=None, capture=False):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.heads, self.dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.dim).transpose(1, 2)
        q, k = rotary(q, cos, sin), rotary(k, cos, sin)
        offset = 0 if past is None else past[0].shape[2]
        if past is not None:
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        present = (k, v)
        k = k.repeat_interleave(self.heads // self.kv_heads, 1)
        v = v.repeat_interleave(self.heads // self.kv_heads, 1)
        weights = None
        if capture or offset:
            # Query positions include the cache offset; future keys stay masked.
            allowed = torch.arange(k.shape[2], device=x.device)[None, :] <= (
                offset + torch.arange(length, device=x.device)[:, None])
            if capture:
                scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dim)
                weights = scores.masked_fill(~allowed, -torch.inf).float().softmax(-1).type_as(q)
                y = weights @ v
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(y.transpose(1, 2).reshape(batch, length, -1)), present, weights


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.mlp = FeedForward(c)

    def forward(self, x, cos, sin, past, capture):
        update, present, weights = self.self_attn(self.input_layernorm(x), cos, sin, past, capture)
        x = x + update
        return x + self.mlp(self.post_attention_layernorm(x)), present, weights


class Backbone(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList([Block(c) for _ in range(c.num_hidden_layers)])
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        dim = c.hidden_size // c.num_attention_heads
        inverse = 1.0 / (c.rope_theta ** (torch.arange(0, dim, 2).float() / dim))
        angles = torch.outer(torch.arange(c.max_position_embeddings), inverse).float()
        self.register_buffer('freqs_cos', torch.cat((angles.cos(), angles.cos()), -1), persistent=False)
        self.register_buffer('freqs_sin', torch.cat((angles.sin(), angles.sin()), -1), persistent=False)


class MiniMind2(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or Config()
        self.model = Backbone(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, ids, past=None, capture=False, last_only=False):
        offset = 0 if past is None else past[0][0].shape[2]
        end = offset + ids.shape[1]
        if end > self.config.max_position_embeddings:
            raise ValueError('Sequence exceeds the pretrained context window; no truncation is applied.')
        cos, sin = self.model.freqs_cos[offset:end], self.model.freqs_sin[offset:end]
        x = self.model.embed_tokens(ids)
        presents, attentions = [], []
        for i, layer in enumerate(self.model.layers):
            x, kv, weights = layer(x, cos, sin, None if past is None else past[i], capture)
            presents.append(kv)
            if capture:
                attentions.append(weights.mean(1))
        x = self.model.norm(x[:, -1:] if last_only else x)
        return self.lm_head(x), presents, attentions

    @torch.inference_mode()
    def generate(self, prompt, cap=128):
        ids, past, generated = prompt, None, []
        for _ in range(cap):
            logits, past, _ = self(ids, past=past, last_only=True)
            token = logits[0, -1].argmax().item()
            generated.append(token)
            if token == 2:
                break
            ids = torch.tensor([[token]], device=prompt.device)
        return generated

    def config_dict(self):
        return asdict(self.config)
