"""Standalone LTX-2 utility primitives adapted from ComfyUI (GPL-3.0-or-later).

These functions intentionally mirror the ComfyUI implementations used by the
Studio sampler and I2V path. Keep numerical parity tests before integration.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Tuple

import torch
import torch.nn.functional as F
from einops import rearrange


def get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=False,
                           downscale_freq_shift=1, scale=1, max_period=10000):
    assert timesteps.ndim == 1, "Timesteps should be a 1d-array"
    half_dim = embedding_dim // 2
    exponent = -math.log(max_period) * torch.arange(
        start=0, end=half_dim, dtype=torch.float32, device=timesteps.device
    )
    exponent = exponent / (half_dim - downscale_freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = scale * emb
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half_dim:], emb[:, :half_dim]], dim=-1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb



def timestep_embedding(timesteps, dim, max_period=10000, repeat_only=False):
    """ComfyUI diffusionmodules.util.timestep_embedding, kept API-compatible."""
    if repeat_only:
        return timesteps[:, None].repeat(1, dim)
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding


def repeat_to_batch_size(tensor, batch_size, dim=0):
    if tensor.shape[dim] > batch_size:
        return tensor.narrow(dim, 0, batch_size)
    if tensor.shape[dim] < batch_size:
        repeats = [1] * tensor.ndim
        repeats[dim] = math.ceil(batch_size / tensor.shape[dim])
        return tensor.repeat(*repeats).narrow(dim, 0, batch_size)
    return tensor


def reshape_mask(input_mask, output_shape):
    dims = len(output_shape) - 2
    if dims == 1:
        scale_mode = "linear"
    elif dims == 2:
        input_mask = input_mask.reshape((-1, 1, input_mask.shape[-2], input_mask.shape[-1]))
        scale_mode = "bilinear"
    elif dims == 3:
        if input_mask.ndim < 5:
            input_mask = input_mask.reshape((1, 1, -1, input_mask.shape[-2], input_mask.shape[-1]))
        scale_mode = "trilinear"
    else:
        raise ValueError(f"Unsupported mask rank for output shape: {tuple(output_shape)}")
    mask = F.interpolate(input_mask, size=output_shape[2:], mode=scale_mode)
    if mask.shape[1] < output_shape[1]:
        mask = mask.repeat((1, output_shape[1]) + (1,) * dims)[:, :output_shape[1]]
    return repeat_to_batch_size(mask, output_shape[0])


def common_upscale(samples, width, height, upscale_method="bilinear", crop="center"):
    orig_shape = tuple(samples.shape)
    if len(orig_shape) > 4:
        samples = samples.reshape(
            samples.shape[0], samples.shape[1], -1, samples.shape[-2], samples.shape[-1]
        )
        samples = samples.movedim(2, 1)
        samples = samples.reshape(-1, orig_shape[1], orig_shape[-2], orig_shape[-1])
    if crop == "center":
        old_width, old_height = samples.shape[-1], samples.shape[-2]
        old_aspect, new_aspect = old_width / old_height, width / height
        x = y = 0
        if old_aspect > new_aspect:
            x = round((old_width - old_width * (new_aspect / old_aspect)) / 2)
        elif old_aspect < new_aspect:
            y = round((old_height - old_height * (old_aspect / new_aspect)) / 2)
        samples = samples.narrow(-2, y, old_height - y * 2).narrow(-1, x, old_width - x * 2)
    if upscale_method in ("bislerp", "lanczos"):
        raise NotImplementedError(f"{upscale_method} is not used by Studio's I2V path")
    out = F.interpolate(samples, size=(height, width), mode=upscale_method)
    if len(orig_shape) == 4:
        return out
    out = out.reshape((orig_shape[0], -1, orig_shape[1], height, width))
    return out.movedim(2, 1).reshape(orig_shape[:-2] + (height, width))


def latent_to_pixel_coords(latent_coords, scale_factors, causal_fix=False):
    shape = [1] * latent_coords.ndim
    shape[1] = -1
    pixel_coords = latent_coords * torch.tensor(
        scale_factors, device=latent_coords.device
    ).view(*shape)
    if causal_fix:
        pixel_coords[:, 0, ...] = (
            pixel_coords[:, 0, ...] + 1 - scale_factors[0]
        ).clamp(min=0)
    return pixel_coords


class Patchifier(ABC):
    def __init__(self, patch_size: int, start_end: bool = False):
        self._patch_size = (1, patch_size, patch_size)
        self.start_end = start_end

    @property
    def patch_size(self):
        return self._patch_size

    def get_latent_coords(self, latent_num_frames, latent_height, latent_width, batch_size, device):
        coords = torch.meshgrid(
            torch.arange(0, latent_num_frames, self._patch_size[0], device=device),
            torch.arange(0, latent_height, self._patch_size[1], device=device),
            torch.arange(0, latent_width, self._patch_size[2], device=device),
            indexing="ij",
        )
        start = torch.stack(coords, dim=0)
        delta = torch.tensor(
            self._patch_size, device=start.device, dtype=start.dtype
        )[:, None, None, None]
        end = start + delta
        start = rearrange(start.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1),
                          "b c f h w -> b c (f h w)", b=batch_size)
        if self.start_end:
            end = rearrange(end.unsqueeze(0).repeat(batch_size, 1, 1, 1, 1),
                            "b c f h w -> b c (f h w)", b=batch_size)
            return torch.stack((start, end), dim=-1)
        return start


class SymmetricPatchifier(Patchifier):
    def patchify(self, latents):
        b, _, f, h, w = latents.shape
        coords = self.get_latent_coords(f, h, w, b, latents.device)
        patches = rearrange(
            latents, "b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)",
            p1=self._patch_size[0], p2=self._patch_size[1], p3=self._patch_size[2]
        )
        return patches, coords

    def unpatchify(self, latents, output_height, output_width, output_num_frames, out_channels):
        h = output_height // self._patch_size[1]
        w = output_width // self._patch_size[2]
        return rearrange(
            latents, "b (f h w) (c p q) -> b c f (h p) (w q)",
            f=output_num_frames, h=h, w=w,
            p=self._patch_size[1], q=self._patch_size[2]
        )


class AudioPatchifier(Patchifier):
    def __init__(self, patch_size, sample_rate=16000, hop_length=160,
                 audio_latent_downsample_factor=4, is_causal=True,
                 start_end=False, shift=0):
        super().__init__(patch_size, start_end=start_end)
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.audio_latent_downsample_factor = audio_latent_downsample_factor
        self.is_causal = is_causal
        self.shift = shift

    def copy_with_shift(self, shift):
        return AudioPatchifier(
            self.patch_size, self.sample_rate, self.hop_length,
            self.audio_latent_downsample_factor, self.is_causal, self.start_end, shift
        )

    def _get_audio_latent_time_in_sec(self, start_latent, end_latent, dtype, device):
        frame = torch.arange(start_latent, end_latent, dtype=dtype, device=device)
        mel = frame * self.audio_latent_downsample_factor
        if self.is_causal:
            mel = (mel + 1 - self.audio_latent_downsample_factor).clip(min=0)
        return mel * self.hop_length / self.sample_rate

    def patchify(self, audio_latents):
        b, _, t, _ = audio_latents.shape
        patches = rearrange(audio_latents, "b c t f -> b t (c f)")
        start = self._get_audio_latent_time_in_sec(
            self.shift, t + self.shift, torch.float32, audio_latents.device
        ).unsqueeze(0).expand(b, -1).unsqueeze(1)
        if self.start_end:
            end = self._get_audio_latent_time_in_sec(
                self.shift + 1, t + self.shift + 1, torch.float32, audio_latents.device
            ).unsqueeze(0).expand(b, -1).unsqueeze(1)
            timings = torch.stack((start, end), dim=-1)
        else:
            timings = start
        return patches, timings

    def unpatchify(self, audio_latents, channels, freq):
        return rearrange(audio_latents, "b t (c f) -> b c t f", c=channels, f=freq)
