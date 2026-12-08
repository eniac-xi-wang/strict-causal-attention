"""Both experimental arms use these exact modules; only visibility changes."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("vanilla", "diagonal_free")


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50257
    context_length: int = 512
    n_layers: int = 8
    hidden_size: int = 512
    n_heads: int = 8
    intermediate_size: int = 2048
    layer_norm_epsilon: float = 1e-5
    init_std: float = 0.02

    def __post_init__(self):
        if min(
            self.vocab_size, self.context_length, self.n_layers, self.hidden_size,
            self.n_heads, self.intermediate_size
        ) <= 0 or self.hidden_size % self.n_heads:
            raise ValueError("Invalid model dimensions")


def visibility_mask(length, variant, device=None):
    """True means visible. The strict mask deliberately has an empty first row."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    return torch.ones(length, length, dtype=torch.bool, device=device).tril(
        diagonal=0 if variant == "vanilla" else -1
    )


def attend(q, k, v, allowed):
    """Numerically defined empty-row attention, independent of SDPA backend.

    Temporarily expose key zero for empty rows, then zero the entire result.
    This dummy key contributes neither value nor gradient to those rows.
    No finite negative constant is used to approximate a fully masked softmax.
    """
    nonempty = allowed.any(dim=-1, keepdim=True)
    dummy = torch.arange(allowed.shape[-1], device=allowed.device) == 0
    safe = allowed | (~nonempty & dummy)
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=safe, dropout_p=0.0)
    return result * nonempty.to(result.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size)
        self.out = nn.Linear(cfg.hidden_size, cfg.hidden_size)

    def forward(self, x, allowed):
        b, t, width = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (z.view(b, t, self.n_heads, width // self.n_heads).transpose(1, 2)
                   for z in (q, k, v))
        y = attend(q, k, v, allowed).transpose(1, 2).contiguous().view(b, t, width)
        # Zero AFTER projection too: a learned output bias must not revive BOS.
        nonempty = allowed.any(dim=-1).squeeze(1).unsqueeze(-1)
        return self.out(y) * nonempty.to(y.dtype)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)
        self.fc = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, x, allowed):
        x = x + self.attn(self.ln1(x), allowed)
        return x + self.proj(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))


class GPT(nn.Module):
    def __init__(self, cfg, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.cfg, self.variant = cfg, variant
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.position = nn.Embedding(cfg.context_length, cfg.hidden_size)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_epsilon)
        self.register_buffer("visibility", visibility_mask(cfg.context_length, variant), persistent=False)
        self.apply(self._initialize)
        for block in self.blocks:
            nn.init.normal_(block.attn.out.weight, std=cfg.init_std / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(block.proj.weight, std=cfg.init_std / math.sqrt(2 * cfg.n_layers))

    def _initialize(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=self.cfg.init_std)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, ids, lengths=None):
        b, t = ids.shape
        if t > self.cfg.context_length:
            raise ValueError("Input exceeds context length")
        positions = torch.arange(t, device=ids.device)
        x = self.embedding(ids) + self.position(positions)
        allowed = self.visibility[:t, :t][None, None, :, :]
        if lengths is not None:
            # lengths includes BOS. Padding is always trailing.
            allowed = allowed & (positions[None, :] < lengths[:, None])[:, None, None, :]
        for block in self.blocks:
            x = block(x, allowed)
        # The output classifier directly uses the input embedding parameter.
        return F.linear(self.final_norm(x), self.embedding.weight)
