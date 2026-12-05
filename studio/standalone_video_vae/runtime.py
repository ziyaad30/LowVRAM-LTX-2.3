# SPDX-License-Identifier: GPL-3.0-or-later
"""CUDA-only LTX-2 Video VAE runtime.

The encode/decode wrapper and tiled fallback follow ComfyUI's comfy.sd.VAE
path for the LTX VideoVAE (including its chunked-I/O contract).
The multidimensional tiler is adapted from ComfyUI comfy/utils.py; see NOTICE.md.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from .causal_video_autoencoder import VideoVAE

LEGACY_KEYS = {
    "per_channel_statistics.channel",
    "per_channel_statistics.mean-of-stds",
    "per_channel_statistics.mean-of-stds_over_std-of-means",
}


@torch.inference_mode()
def tiled_scale_multidim(
    samples,
    function,
    tile=(64, 64),
    overlap=8,
    upscale_amount=4,
    out_channels=3,
    output_device="cpu",
    downscale=False,
    index_formulas=None,
):
    """ComfyUI's weighted multidimensional tiler, adapted without UI progress."""
    dims = len(tile)
    if not isinstance(upscale_amount, (tuple, list)):
        upscale_amount = [upscale_amount] * dims
    if not isinstance(overlap, (tuple, list)):
        overlap = [overlap] * dims
    if index_formulas is None:
        index_formulas = upscale_amount
    if not isinstance(index_formulas, (tuple, list)):
        index_formulas = [index_formulas] * dims

    def get_scale(dim, value):
        factor = upscale_amount[dim]
        if callable(factor):
            return factor(value)
        return value / factor if downscale else factor * value

    def get_position(dim, value):
        factor = index_formulas[dim]
        if callable(factor):
            return factor(value)
        return value / factor if downscale else factor * value

    def scaled_shape(shape):
        return [round(get_scale(i, value)) for i, value in enumerate(shape)]

    output = torch.empty(
        [samples.shape[0], out_channels] + scaled_shape(samples.shape[2:]),
        device=output_device,
    )

    for batch_index in range(samples.shape[0]):
        source = samples[batch_index:batch_index + 1]
        if all(source.shape[d + 2] <= tile[d] for d in range(dims)):
            output[batch_index:batch_index + 1] = function(source).to(output_device)
            continue

        accumulated = output[batch_index:batch_index + 1].zero_()
        divisor = torch.zeros(
            [source.shape[0], 1] + scaled_shape(source.shape[2:]),
            device=output_device,
        )
        positions = [
            range(0, source.shape[d + 2] - overlap[d], tile[d] - overlap[d])
            if source.shape[d + 2] > tile[d] else [0]
            for d in range(dims)
        ]

        for origin in itertools.product(*positions):
            source_tile = source
            destination = []
            for dim in range(dims):
                pos = max(0, min(source.shape[dim + 2] - overlap[dim], origin[dim]))
                length = min(tile[dim], source.shape[dim + 2] - pos)
                source_tile = source_tile.narrow(dim + 2, pos, length)
                destination.append(round(get_position(dim, pos)))

            tile_output = function(source_tile).to(output_device)
            mask = torch.ones([1, 1] + list(tile_output.shape[2:]), device=output_device)
            for dim in range(2, dims + 2):
                feather = round(get_scale(dim - 2, overlap[dim - 2]))
                if feather >= mask.shape[dim]:
                    continue
                for offset in range(feather):
                    weight = (offset + 1) / feather
                    mask.narrow(dim, offset, 1).mul_(weight)
                    mask.narrow(dim, mask.shape[dim] - 1 - offset, 1).mul_(weight)

            dst, dst_div, src, src_mask = accumulated, divisor, tile_output, mask
            for dim in range(dims):
                axis = dim + 2
                length = min(src.shape[axis], dst.shape[axis] - destination[dim])
                dst = dst.narrow(axis, destination[dim], length)
                dst_div = dst_div.narrow(axis, destination[dim], length)
                if length < src.shape[axis]:
                    src = src.narrow(axis, 0, length)
                    src_mask = src_mask.narrow(axis, 0, length)

            dst.add_(src * src_mask)
            dst_div.add_(src_mask)

        accumulated.div_(divisor)

    return output


class StandaloneVideoVAE:
    """Loads checkpoint weights and exposes ComfyUI-compatible VAE I/O."""

    latent_channels = 128
    latent_dim = 3
    output_channels = 3
    downscale_ratio = (lambda n: max(0, math.floor((n + 7) / 8)), 32, 32)
    downscale_index_formula = (8, 32, 32)
    upscale_ratio = (lambda n: max(0, n * 8 - 7), 32, 32)
    upscale_index_formula = (8, 32, 32)
    crop_input = True
    not_video = False

    def __init__(self, checkpoint_path: str, allow_tiled_fallback: bool = True, cpu_storage_dtype: torch.dtype | None = None):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU inference fallback is disabled.")
        self.allow_tiled_fallback = bool(allow_tiled_fallback)
        self.path = Path(checkpoint_path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"Video VAE checkpoint not found: {self.path}")
        self.device = torch.device("cuda:0")
        # Match ComfyUI's LTX VAE working_dtypes exactly: [BF16, FP32].
        # ComfyUI falls back to FP32 when the GPU cannot execute BF16 (e.g. GTX 1650).
        # FP16 is deliberately not selected because it is not a ComfyUI working dtype.
        # Match ComfyUI model_management.should_use_bf16():
        # NVIDIA BF16 is selected only on compute capability 8.0+.
        # torch.cuda.is_bf16_supported() alone can report emulated support
        # on older GPUs (including Turing), which ComfyUI deliberately rejects.
        cuda_props = torch.cuda.get_device_properties(self.device)
        native_bf16 = cuda_props.major >= 8
        self.dtype = torch.bfloat16 if native_bf16 else torch.float32
        # Optional low-memory host storage for debug experiments. GPU compute
        # remains in the ComfyUI-compatible dtype selected above.
        self.cpu_storage_dtype = cpu_storage_dtype or self.dtype

        torch.cuda.synchronize(self.device)
        _, total_bytes = torch.cuda.mem_get_info(self.device)
        # Keep the complete checkpoint resident in system RAM. Only the active
        # encoder OR decoder is staged on CUDA for an operation.
        with safe_open(str(self.path), framework="pt", device="cpu") as checkpoint:
            metadata = checkpoint.metadata() or {}
            raw_config = metadata.get("config")
            if not raw_config:
                raise ValueError("Checkpoint metadata does not contain a VAE config.")
            root = json.loads(raw_config)
            self.config = root.get("vae", root)
            # Build meta parameters directly in the selected host storage dtype.
            # This avoids allocating a full FP32 CPU model and then making a
            # second BF16 copy when the experimental storage mode is enabled.
            previous_default_dtype = torch.get_default_dtype()
            try:
                if self.cpu_storage_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                    torch.set_default_dtype(self.cpu_storage_dtype)
                with torch.device("meta"):
                    model = VideoVAE(version=2, config=self.config)
            finally:
                torch.set_default_dtype(previous_default_dtype)

            model_keys = set(model.state_dict())
            checkpoint_keys_all = set(checkpoint.keys())
            self.checkpoint_tensor_count = len(checkpoint_keys_all)
            checkpoint_keys = checkpoint_keys_all - LEGACY_KEYS
            missing = sorted(model_keys - checkpoint_keys)
            unexpected = sorted(checkpoint_keys - model_keys)
            if missing or unexpected:
                raise RuntimeError(
                    f"VAE checkpoint key mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}"
                )

            state_shapes = {
                key: tuple(value.shape) for key, value in model.state_dict().items()
            }
            mismatches = [
                key for key in model_keys
                if state_shapes[key] != tuple(checkpoint.get_slice(key).get_shape())
            ]
            if mismatches:
                raise RuntimeError(f"VAE checkpoint shape mismatch: {mismatches[:8]}")

            model = model.to_empty(device="cpu").eval()
            state = model.state_dict()
            with torch.no_grad():
                for key, target in state.items():
                    source = checkpoint.get_tensor(key)
                    target.copy_(source.to(device="cpu", dtype=self.cpu_storage_dtype))
                    del source
            del state

        torch.cuda.synchronize(self.device)
        self.model = model
        self.loaded_tensor_count = len(model_keys)
        self.total_vram_mb = round(total_bytes / 1024**2, 1)

    def _crop_input(self, pixels):
        # Exact equivalent of comfy.sd.VAE.vae_encode_crop_pixels().
        if self.crop_input:
            for dim in range(1, pixels.ndim - 1):
                size = pixels.shape[dim]
                cropped = (size // 32) * 32
                offset = (size % 32) // 2
                if cropped != size:
                    pixels = pixels.narrow(dim, offset, cropped)
        if pixels.shape[-1] > self.output_channels:
            pixels = pixels[..., :self.output_channels]
        return pixels

    @torch.inference_mode()
    def encode(self, pixels):
        # Mirrors comfy.sd.VAE.encode() for latent_dim=3, not_video=False.
        if pixels.ndim != 4:
            raise ValueError(
                f"ComfyUI VAE.encode expects B,H,W,C pixels, got {tuple(pixels.shape)}"
            )
        if pixels.shape[0] != 1:
            raise ValueError("LTX-2 reference-image encoding currently requires batch size 1.")

        pixel_samples = self._crop_input(pixels).movedim(-1, 1)
        pixel_samples = pixel_samples.movedim(1, 0).unsqueeze(0)

        encoder = self.model.encoder
        try:
            # Stage only the encoder; all decoder weights remain in system RAM.
            encoder.to(device=self.device, dtype=self.dtype)
            # ComfyUI keeps input on the intermediate device and lets the
            # chunked encoder move each temporal chunk to the compute device.
            pixels_in = (pixel_samples * 2.0 - 1.0).to(dtype=self.dtype)
            encoded = self.model.encode(pixels_in, device=self.device)
            return encoded.to(device="cpu", dtype=torch.float32)
        except torch.cuda.OutOfMemoryError:
            import gc
            encoder.to(device="cpu", dtype=self.cpu_storage_dtype)
            gc.collect()
            torch.cuda.empty_cache()
            if not self.allow_tiled_fallback:
                raise RuntimeError("Standalone VAE encode ran out of CUDA memory; tiled fallback is disabled for this test.")
        finally:
            encoder.to(device="cpu", dtype=self.cpu_storage_dtype)
            torch.cuda.empty_cache()

        # Exact ComfyUI VAE.encode() OOM fallback: tile=256px, overlap=64px.
        def encode_tile(tile_pixels):
            model_input = (tile_pixels * 2.0 - 1.0).to(
                dtype=self.dtype, device=self.device
            )
            encoder.to(device=self.device, dtype=self.dtype)
            try:
                return self.model.encode(model_input).to(dtype=torch.float32, device="cpu")
            finally:
                encoder.to(device="cpu", dtype=self.cpu_storage_dtype)
                torch.cuda.empty_cache()

        return tiled_scale_multidim(
            pixel_samples,
            encode_tile,
            tile=(9999, 256, 256),
            overlap=(1, 64, 64),
            upscale_amount=self.downscale_ratio,
            out_channels=self.latent_channels,
            output_device="cpu",
            downscale=True,
            index_formulas=self.downscale_index_formula,
        )

    @torch.inference_mode()
    def decode(self, latent):
        # Mirrors comfy.sd.VAE.decode()'s chunked-I/O path.
        if latent.ndim != 5 or latent.shape[1] != self.latent_channels:
            raise ValueError(
                f"ComfyUI VAE.decode expects B,128,T,H,W latents, got {tuple(latent.shape)}"
            )
        samples_in = latent
        output_shape = self.model.decode_output_shape(samples_in.shape)
        decoder = self.model.decoder
        try:
            # Stage only the decoder; encoder weights remain in system RAM.
            decoder.to(device=self.device, dtype=self.dtype)
            samples = samples_in.to(device=self.device, dtype=self.dtype)
            # ComfyUI preallocates the final output and lets the decoder write
            # temporal chunks directly into it via output_buffer.
            pixel_samples = torch.empty(output_shape, device="cpu", dtype=torch.float32)
            self.model.decode(samples, output_buffer=pixel_samples)
        except torch.cuda.OutOfMemoryError:
            import gc
            decoder.to(device="cpu", dtype=self.cpu_storage_dtype)
            gc.collect()
            torch.cuda.empty_cache()
            if not self.allow_tiled_fallback:
                raise RuntimeError("Standalone VAE decode ran out of CUDA memory; tiled decoding is disabled for this test.")

            # Exact ComfyUI VAE.decode() 3D OOM fallback:
            # tile = 256 / spatial_compression(32) = 8 latent pixels;
            # overlap = tile / 4 = 2.
            def decode_tile(tile_latent):
                tile_latent = tile_latent.to(device=self.device, dtype=self.dtype)
                decoder.to(device=self.device, dtype=self.dtype)
                try:
                    return self.model.decode(tile_latent).to(dtype=torch.float32, device="cpu")
                finally:
                    decoder.to(device="cpu", dtype=self.cpu_storage_dtype)
                    torch.cuda.empty_cache()

            pixel_samples = tiled_scale_multidim(
                samples_in,
                decode_tile,
                tile=(9999, 8, 8),
                overlap=(1, 2, 2),
                upscale_amount=self.upscale_ratio,
                out_channels=self.output_channels,
                output_device="cpu",
                index_formulas=self.upscale_index_formula,
            )
        finally:
            decoder.to(device="cpu", dtype=self.cpu_storage_dtype)
            torch.cuda.empty_cache()

        # ComfyUI's process_output() followed by decode()'s B,C,T,H,W -> B,T,H,W,C.
        pixel_samples.add_(1.0).div_(2.0).clamp_(0.0, 1.0)
        return pixel_samples.movedim(1, -1).contiguous()

    def close(self):
        model = getattr(self, "model", None)
        if model is not None:
            del self.model
        del model
        import gc
        gc.collect()
        torch.cuda.empty_cache()
