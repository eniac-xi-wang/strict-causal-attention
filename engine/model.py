"""The frozen GPT backbone with native causal SDPA for both visibility rules."""
import sys

import torch
from torch import nn
from torch.nn import functional as F

from common import SPEC
sys.path.insert(0,str(SPEC/'reference'))
from diagonal_gpt.model import GPT, ModelConfig
from diagonal_gpt.training import learning_rate


class HeadRMSNorm(nn.Module):
    """Qwen3 Q/K normalization, with a channel gain shared across heads."""
    def __init__(self, head_dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class NativeAttention(nn.Module):
    def __init__(self, attention, variant, qk_norm_eps=None):
        super().__init__()
        self.qkv, self.out = attention.qkv, attention.out
        self.n_heads, self.variant = attention.n_heads, variant
        self.q_norm = self.k_norm = None
        if qk_norm_eps is not None:
            head_dim = self.qkv.in_features // self.n_heads
            self.q_norm = HeadRMSNorm(head_dim, qk_norm_eps)
            self.k_norm = HeadRMSNorm(head_dim, qk_norm_eps)

    def forward(self, x, unused_mask):
        b,t,w = x.shape
        q,k,v = [p.view(b,t,self.n_heads,w//self.n_heads).transpose(1,2)
                 for p in self.qkv(x).chunk(3,dim=-1)]
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.variant == 'vanilla':
            z = F.scaled_dot_product_attention(q,k,v,is_causal=True)
            return self.out(z.transpose(1,2).reshape(b,t,w))
        # Shift only the query/key alignment, without shifting positions or residuals.
        if t == 1:
            return self.out((q+k+v).transpose(1,2).reshape(b,1,w))*0
        z = F.scaled_dot_product_attention(q[:,:,1:],k[:,:,:-1],v[:,:,:-1],is_causal=True)
        tail = self.out(z.transpose(1,2).reshape(b,t-1,w))
        return F.pad(tail,(0,0,1,0))


class PackedGPT(GPT):
    def __init__(self,cfg,variant,qk_norm_eps=None):
        super().__init__(cfg,variant)
        for block in self.blocks:
            block.attn=NativeAttention(block.attn,variant,qk_norm_eps)

    def forward(self,ids):
        x=self.embedding(ids)+self.position(torch.arange(ids.shape[1],device=ids.device))
        for block in self.blocks:x=block(x,None)
        return F.linear(self.final_norm(x),self.embedding.weight)


def seed_model(config,variant,seed):
    config = dict(config)
    qk_norm_eps = config.pop('qk_norm_eps', None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return PackedGPT(ModelConfig(**config),variant,qk_norm_eps)
