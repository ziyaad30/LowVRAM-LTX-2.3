"""Standalone LTX RoPE operations adapted from ComfyUI (GPL-3.0-or-later).

This module keeps the sampler's current LTX split-RoPE layout and float32
frequency construction while replacing ComfyUI's model helper dependency.
"""
from __future__ import annotations

import math

import numpy as np
import torch


def _log_base(value: float, base: float) -> float:
    return float(np.log(value) / np.log(base))


def generate_freq_grid_np(
    positional_embedding_theta: float,
    positional_embedding_max_pos_count: int,
    inner_dim: int,
    _=None,
) -> torch.Tensor:
    theta = positional_embedding_theta
    n_elem = 2 * positional_embedding_max_pos_count
    values = np.power(
        theta,
        np.linspace(
            _log_base(1, theta),
            _log_base(theta, theta),
            inner_dim // n_elem,
            dtype=np.float64,
        ),
    )
    return torch.tensor(values * math.pi / 2, dtype=torch.float32)


def get_fractional_positions(indices_grid: torch.Tensor, max_pos) -> torch.Tensor:
    n_pos_dims = indices_grid.shape[1]
    if n_pos_dims != len(max_pos):
        raise ValueError(
            f"Number of position dimensions ({n_pos_dims}) must match "
            f"max_pos length ({len(max_pos)})"
        )
    return torch.stack(
        [indices_grid[:, i] / max_pos[i] for i in range(n_pos_dims)], dim=-1
    )


def generate_freqs(
    indices: torch.Tensor,
    indices_grid: torch.Tensor,
    max_pos,
    use_middle_indices_grid: bool,
) -> torch.Tensor:
    if use_middle_indices_grid:
        if indices_grid.ndim != 4 or indices_grid.shape[-1] != 2:
            raise ValueError("Middle-index RoPE coordinates must have shape [B,D,T,2]")
        indices_grid = (indices_grid[..., 0] + indices_grid[..., 1]) / 2.0
    elif indices_grid.ndim == 4:
        indices_grid = indices_grid[..., 0]

    fractional_positions = get_fractional_positions(indices_grid, max_pos)
    indices = indices.to(device=fractional_positions.device)
    return (
        (indices * (fractional_positions.unsqueeze(-1) * 2 - 1))
        .transpose(-1, -2)
        .flatten(2)
    )


def freqs_cis_matrix(
    freqs: torch.Tensor,
    pad_size: int,
    split_mode: bool,
    num_attention_heads: int,
    out_dtype: torch.dtype,
):
    cos_freq = freqs.cos().to(out_dtype)
    sin_freq = freqs.sin().to(out_dtype)
    if pad_size:
        matrix_pad_size = pad_size if split_mode else pad_size // 2
        cos_padding = torch.ones_like(cos_freq[:, :, :matrix_pad_size])
        sin_padding = torch.zeros_like(sin_freq[:, :, :matrix_pad_size])
        cos_freq = torch.cat((cos_padding, cos_freq), dim=-1)
        sin_freq = torch.cat((sin_padding, sin_freq), dim=-1)

    batch, tokens, half_head_dim = cos_freq.shape
    if half_head_dim % num_attention_heads:
        raise ValueError("RoPE frequency width must divide evenly across attention heads")
    cos_freq = cos_freq.reshape(
        batch, tokens, num_attention_heads, half_head_dim // num_attention_heads
    )
    sin_freq = sin_freq.reshape(
        batch, tokens, num_attention_heads, half_head_dim // num_attention_heads
    )
    rotation_matrix = torch.stack(
        (cos_freq, -sin_freq, sin_freq, cos_freq), dim=-1
    )
    return rotation_matrix.reshape(*rotation_matrix.shape[:-1], 2, 2), split_mode


def apply_rotary_emb(input_tensor: torch.Tensor, freqs_cis):
    """Pure-PyTorch equivalent of ComfyUI's LTX apply_rotary_emb.

    Mirrors its training-path tensor layout exactly. This is mathematically
    equivalent to the fused quantized inference kernels for ordinary tensors.
    """
    rotation_matrix, split_pe = freqs_cis
    original_shape = input_tensor.shape
    input_tensor = input_tensor.reshape(
        input_tensor.shape[0], input_tensor.shape[1], rotation_matrix.shape[2], -1
    )

    if split_pe:
        paired = input_tensor.reshape(
            *input_tensor.shape[:-1], 2, -1
        ).movedim(-2, -1).unsqueeze(-2)
    else:
        paired = input_tensor.reshape(*input_tensor.shape[:-1], -1, 1, 2)

    paired = paired.to(rotation_matrix.dtype)
    output = (
        rotation_matrix[..., 0] * paired[..., 0]
        + rotation_matrix[..., 1] * paired[..., 1]
    )
    if split_pe:
        output = output.movedim(-1, -2)
    output = output.reshape(input_tensor.shape).type_as(input_tensor)
    return output.reshape(original_shape)
