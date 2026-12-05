"""Standalone PyTorch implementation of the official LTX-2 1D AV embeddings connector.

Architecture and tensor naming follow ComfyUI's LTX Embeddings1DConnector.
No ComfyUI modules are imported.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _frequency_indices(theta: float, inner_dim: int) -> torch.Tensor:
    # Match ComfyUI generate_freq_grid_np(..., max_pos_count=1, inner_dim).
    powers = np.power(
        theta,
        np.linspace(0.0, 1.0, inner_dim // 2, dtype=np.float64),
    )
    return torch.tensor(powers * math.pi / 2.0, dtype=torch.float32)


def _rotation_matrix(length: int, inner_dim: int, heads: int, device, dtype):
    indices = _frequency_indices(10000.0, inner_dim).to(device=device)
    positions = torch.arange(length, device=device, dtype=torch.float32)
    fractional = positions.view(1, 1, length) / 4096.0
    # Official connector uses spacing="exp" and double_precision_rope=True.
    freqs = (indices.view(1, -1, 1) * fractional).transpose(-1, -2).flatten(2)
    pad = inner_dim // 2 - freqs.shape[-1]
    if pad < 0:
        raise RuntimeError(f"Connector RoPE frequency width overflow: {freqs.shape[-1]}")
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    if pad:
        cos = torch.cat((torch.ones_like(cos[..., :pad]), cos), dim=-1)
        sin = torch.cat((torch.zeros_like(sin[..., :pad]), sin), dim=-1)
    batch, tokens, half = cos.shape
    cos = cos.reshape(batch, tokens, heads, half // heads)
    sin = sin.reshape(batch, tokens, heads, half // heads)
    matrix = torch.stack((cos, -sin, sin, cos), dim=-1)
    return matrix.reshape(*matrix.shape[:-1], 2, 2)


def _apply_split_rope(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    original = x.shape
    x = x.reshape(x.shape[0], x.shape[1], matrix.shape[2], -1)
    paired = x.reshape(*x.shape[:-1], 2, -1).movedim(-2, -1).unsqueeze(-2)
    paired = paired.to(matrix.dtype)
    rotated = matrix[..., 0] * paired[..., 0] + matrix[..., 1] * paired[..., 1]
    rotated = rotated.movedim(-1, -2).reshape(x.shape).to(x.dtype)
    return rotated.reshape(original)


class _Attention1D(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, *, dtype, device):
        super().__init__()
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.q_norm = nn.RMSNorm(inner, eps=1e-5, dtype=dtype, device=device)
        self.k_norm = nn.RMSNorm(inner, eps=1e-5, dtype=dtype, device=device)
        self.to_q = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_k = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_v = nn.Linear(dim, inner, bias=True, dtype=dtype, device=device)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, dtype=dtype, device=device), nn.Dropout(0.0))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, rope: torch.Tensor):
        batch, tokens, _ = x.shape
        q = self.q_norm(self.to_q(x))
        k = self.k_norm(self.to_k(x))
        v = self.to_v(x)
        q = _apply_split_rope(q, rope)
        k = _apply_split_rope(k, rope)
        q = q.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        attended = attended.transpose(1, 2).contiguous().reshape(batch, tokens, -1)
        return self.to_out(attended)


class _TransformerBlock1D(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, *, dtype, device):
        super().__init__()
        self.attn1 = _Attention1D(dim, heads, head_dim, dtype=dtype, device=device)
        self.ff = nn.Module()
        self.ff.net = nn.Sequential(
            nn.Module(),
            nn.Dropout(0.0),
            nn.Linear(dim * 4, dim, bias=True, dtype=dtype, device=device),
        )
        self.ff.net[0].proj = nn.Linear(dim, dim * 4, bias=True, dtype=dtype, device=device)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor, rope: torch.Tensor):
        norm = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
        hidden = hidden + self.attn1(norm, mask, rope)
        norm = F.rms_norm(hidden, (hidden.shape[-1],), eps=1e-6)
        ff = F.gelu(self.ff.net[0].proj(norm), approximate="tanh")
        hidden = hidden + self.ff.net[2](ff)
        return hidden


class StandaloneEmbeddings1DConnector(nn.Module):
    def __init__(
        self,
        attention_head_dim: int = 128,
        num_attention_heads: int = 30,
        num_layers: int = 2,
        positional_embedding_max_pos=(4096,),
        num_learnable_registers: int = 128,
        *,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    ):
        super().__init__()
        self.inner_dim = int(attention_head_dim) * int(num_attention_heads)
        self.num_attention_heads = int(num_attention_heads)
        self.positional_embedding_max_pos = tuple(positional_embedding_max_pos)
        self.num_learnable_registers = int(num_learnable_registers)
        self.transformer_1d_blocks = nn.ModuleList([
            _TransformerBlock1D(
                self.inner_dim, self.num_attention_heads, int(attention_head_dim),
                dtype=dtype, device=device,
            )
            for _ in range(int(num_layers))
        ])
        self.learnable_registers = nn.Parameter(
            torch.empty(self.num_learnable_registers, self.inner_dim, dtype=dtype, device=device)
        )

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.inner_dim:
            raise ValueError(
                f"Expected connector input [B,T,{self.inner_dim}], got {tuple(hidden_states.shape)}"
            )
        if self.num_learnable_registers:
            count = math.ceil(max(1024, hidden_states.shape[1]) / self.num_learnable_registers)
            registers = torch.tile(self.learnable_registers.to(hidden_states), (count, 1))
            hidden_states = torch.cat((
                hidden_states,
                registers[hidden_states.shape[1]:].unsqueeze(0).expand(hidden_states.shape[0], -1, -1),
            ), dim=1)
            if attention_mask is not None:
                attention_mask = torch.zeros(
                    (1, 1, 1, hidden_states.shape[1]),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
        positions = torch.arange(hidden_states.shape[1], dtype=torch.float32, device=hidden_states.device)
        fractional = positions.view(1, 1, -1) / float(self.positional_embedding_max_pos[0])
        indices = _frequency_indices(10000.0, self.inner_dim).to(hidden_states.device)
        freqs = (indices.view(1, -1, 1) * fractional).transpose(-1, -2).flatten(2)
        expected = self.inner_dim // 2
        pad = expected - freqs.shape[-1]
        cos, sin = freqs.cos().to(hidden_states.dtype), freqs.sin().to(hidden_states.dtype)
        if pad:
            cos = torch.cat((torch.ones_like(cos[..., :pad]), cos), dim=-1)
            sin = torch.cat((torch.zeros_like(sin[..., :pad]), sin), dim=-1)
        batch, tokens, half = cos.shape
        cos = cos.reshape(batch, tokens, self.num_attention_heads, half // self.num_attention_heads)
        sin = sin.reshape(batch, tokens, self.num_attention_heads, half // self.num_attention_heads)
        matrix = torch.stack((cos, -sin, sin, cos), dim=-1).reshape(
            batch, tokens, self.num_attention_heads, half // self.num_attention_heads, 2, 2
        )
        mask = attention_mask
        for block in self.transformer_1d_blocks:
            hidden_states = block(hidden_states, mask, matrix)
        hidden_states = F.rms_norm(hidden_states, (hidden_states.shape[-1],), eps=1e-6)
        return hidden_states, attention_mask
