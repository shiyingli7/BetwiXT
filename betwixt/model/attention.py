"""BiXT attention primitives.

The BiXT block alternates *cross*-attention between the two view streams and
*self*-attention within each view, both interleaved with FFN sub-layers and
DropPath regularisation. The cross-attention is bidirectional in one shot:
the same matmul produces tokens_a → tokens_b updates and the transpose gives
tokens_b → tokens_a updates.
"""
from typing import Tuple

import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Stochastic depth (per-sample drop) — same as timm's implementation."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.empty(shape, device=x.device, dtype=x.dtype).bernoulli_(keep)
        return x.div(keep) * mask


class Mlp(nn.Module):
    """Standard transformer FFN: Linear → GELU → Dropout → Linear → Dropout."""

    def __init__(self, in_features: int, hidden_features: int,
                 act_layer=nn.GELU, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class BiXTCrossAttention(nn.Module):
    """Bidirectional cross-attention between view A and view B (shared scores).

    A single (r_a · r_b^T) attention matrix is computed once; the forward direction
    sends value_b to view A, the transposed-and-softmaxed direction sends value_a
    back to view B. This halves the cost compared to two separate cross-attns.
    """

    def __init__(self, dim_a: int, dim_b: int, dim_attn: int,
                 num_heads: int = 8, rv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim_attn % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads
        self.scale = self.head_dim ** -0.5
        self.dim_attn = dim_attn

        self.rv_a = nn.Linear(dim_a, dim_attn * 2, bias=rv_bias)
        self.rv_b = nn.Linear(dim_b, dim_attn * 2, bias=rv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_drop_T = nn.Dropout(attn_drop)
        self.proj_a = nn.Linear(dim_attn, dim_a)
        self.proj_b = nn.Linear(dim_attn, dim_b)
        self.proj_drop_a = nn.Dropout(proj_drop)
        self.proj_drop_b = nn.Dropout(proj_drop)

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N_a, _ = x_a.shape
        _, N_b, _ = x_b.shape

        rv_a = self.rv_a(x_a).reshape(B, N_a, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        r_a, v_a = rv_a.unbind(0)
        rv_b = self.rv_b(x_b).reshape(B, N_b, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        r_b, v_b = rv_b.unbind(0)

        attn = (r_a @ r_b.transpose(-2, -1)) * self.scale
        attn_T = attn.transpose(-2, -1)
        attn = self.attn_drop(attn.softmax(dim=-1))
        attn_T = self.attn_drop_T(attn_T.softmax(dim=-1))

        out_a = self.proj_drop_a(self.proj_a(
            (attn @ v_b).transpose(1, 2).reshape(B, N_a, self.dim_attn)))
        out_b = self.proj_drop_b(self.proj_b(
            (attn_T @ v_a).transpose(1, 2).reshape(B, N_b, self.dim_attn)))
        return out_a, out_b


class SelfAttention(nn.Module):
    """Standard multi-head self-attention block."""

    def __init__(self, dim: int, dim_attn: int, num_heads: int = 8,
                 qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert dim_attn % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim_attn // num_heads
        self.scale = self.head_dim ** -0.5
        self.dim_attn = dim_attn
        self.qkv = nn.Linear(dim, dim_attn * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim_attn, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = self.attn_drop((q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1))
        return self.proj_drop(self.proj((attn @ v).transpose(1, 2).reshape(B, N, self.dim_attn)))


class BiXTBlock(nn.Module):
    """Cross-attn → FFN → Self-attn → FFN, run on both view streams in parallel."""

    def __init__(self, dim_a: int, dim_b: int, dim_attn: int,
                 ca_num_heads: int, sa_num_heads: int,
                 mlp_ratio: float = 4.0, qkv_bias: bool = True, rv_bias: bool = True,
                 drop: float = 0.0, attn_drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.norm_ca_a = nn.LayerNorm(dim_a)
        self.norm_ca_b = nn.LayerNorm(dim_b)
        self.cross_attn = BiXTCrossAttention(
            dim_a, dim_b, dim_attn, num_heads=ca_num_heads,
            rv_bias=rv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path_ca_a = DropPath(drop_path)
        self.drop_path_ca_b = DropPath(drop_path)

        self.norm_ffn_a = nn.LayerNorm(dim_a)
        self.norm_ffn_b = nn.LayerNorm(dim_b)
        self.ffn_a = Mlp(dim_a, int(dim_a * mlp_ratio), drop=drop)
        self.ffn_b = Mlp(dim_b, int(dim_b * mlp_ratio), drop=drop)
        self.drop_path_ffn_a = DropPath(drop_path)
        self.drop_path_ffn_b = DropPath(drop_path)

        self.norm_sa_a = nn.LayerNorm(dim_a)
        self.norm_sa_b = nn.LayerNorm(dim_b)
        self.sa_a = SelfAttention(dim_a, dim_a, num_heads=sa_num_heads,
                                  qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.sa_b = SelfAttention(dim_b, dim_b, num_heads=sa_num_heads,
                                  qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path_sa_a = DropPath(drop_path)
        self.drop_path_sa_b = DropPath(drop_path)

        self.norm_sa_ffn_a = nn.LayerNorm(dim_a)
        self.norm_sa_ffn_b = nn.LayerNorm(dim_b)
        self.sa_ffn_a = Mlp(dim_a, int(dim_a * mlp_ratio), drop=drop)
        self.sa_ffn_b = Mlp(dim_b, int(dim_b * mlp_ratio), drop=drop)
        self.drop_path_sa_ffn_a = DropPath(drop_path)
        self.drop_path_sa_ffn_b = DropPath(drop_path)

    def forward(self, tokens_a: torch.Tensor, tokens_b: torch.Tensor):
        ca_a, ca_b = self.cross_attn(self.norm_ca_a(tokens_a), self.norm_ca_b(tokens_b))
        tokens_a = tokens_a + self.drop_path_ca_a(ca_a)
        tokens_b = tokens_b + self.drop_path_ca_b(ca_b)
        tokens_a = tokens_a + self.drop_path_ffn_a(self.ffn_a(self.norm_ffn_a(tokens_a)))
        tokens_b = tokens_b + self.drop_path_ffn_b(self.ffn_b(self.norm_ffn_b(tokens_b)))
        tokens_a = tokens_a + self.drop_path_sa_a(self.sa_a(self.norm_sa_a(tokens_a)))
        tokens_b = tokens_b + self.drop_path_sa_b(self.sa_b(self.norm_sa_b(tokens_b)))
        tokens_a = tokens_a + self.drop_path_sa_ffn_a(self.sa_ffn_a(self.norm_sa_ffn_a(tokens_a)))
        tokens_b = tokens_b + self.drop_path_sa_ffn_b(self.sa_ffn_b(self.norm_sa_ffn_b(tokens_b)))
        return tokens_a, tokens_b
