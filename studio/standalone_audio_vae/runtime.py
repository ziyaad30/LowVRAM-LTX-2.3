# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from ComfyUI (https://github.com/Comfy-Org/ComfyUI), GPL-3.0.
# Audio DSP helpers are adapted from TorchAudio and retain their BSD-2-Clause notice.
from __future__ import annotations
from pathlib import Path
import torch
from safetensors import safe_open
from .audio_vae import AudioVAE

# ComfyUI's LTX Audio VAE wrapper uses downscale_ratio=4096 and crops
# waveform input to a centered multiple of this value before encoding.
COMFY_AUDIO_INPUT_CROP = 4096


class StandaloneAudioVAE:
    """Standalone checkpoint loader and CUDA Audio VAE execution wrapper."""
    def __init__(self, checkpoint: str, device: str = "cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("Standalone Audio VAE requires CUDA; CPU fallback is disabled.")
        self.checkpoint = str(Path(checkpoint).expanduser())
        self.device = torch.device(device)
        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(self.checkpoint)
        with safe_open(self.checkpoint, framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            config = metadata.get("config")
            if not config:
                raise RuntimeError("Audio VAE checkpoint is missing config metadata.")
            model = AudioVAE(metadata)
            state = {}
            for key in f.keys():
                if key.startswith("audio_vae."):
                    state["autoencoder." + key[len("audio_vae."):]] = f.get_tensor(key)
                elif key.startswith("vocoder."):
                    state[key] = f.get_tensor(key)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Audio VAE checkpoint mismatch: missing={len(missing)} unexpected={len(unexpected)}; first_missing={missing[:8]} first_unexpected={unexpected[:8]}")
        del state
        model.eval()
        self.model = model.to(device=self.device, dtype=torch.float32)
        self.closed = False

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor, sample_rate: int = 44100):
        if self.closed:
            raise RuntimeError("Audio VAE is closed")
        waveform = waveform.to(self.device)
        if waveform.ndim != 3:
            raise ValueError(f"Expected waveform [B,C,L], got {tuple(waveform.shape)}")
        # Match VAE.vae_encode_crop_pixels() in ComfyUI's native wrapper:
        # crop the temporal dimension to a centered multiple of 4096 samples.
        length = waveform.shape[-1]
        cropped_length = (length // COMFY_AUDIO_INPUT_CROP) * COMFY_AUDIO_INPUT_CROP
        offset = (length % COMFY_AUDIO_INPUT_CROP) // 2
        waveform = waveform[..., offset:offset + cropped_length].contiguous()
        return self.model.encode(waveform, sample_rate=sample_rate)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor):
        if self.closed:
            raise RuntimeError("Audio VAE is closed")
        return self.model.decode(latents.to(self.device))

    @property
    def output_sample_rate(self):
        return int(self.model.output_sample_rate)

    @property
    def first_stage_model(self):
        # Compatibility facade for the Studio engine's latent-shape contract.
        return self

    @property
    def latent_channels(self):
        return int(self.model.latent_channels)

    @property
    def latent_dim(self):
        return 2

    @property
    def latent_frequency_bins(self):
        return int(self.model.latent_frequency_bins)

    def num_of_latents_from_frames(self, frames_number: int, frame_rate: float) -> int:
        return int(self.model.num_of_latents_from_frames(frames_number, frame_rate))

    def close(self):
        if not self.closed:
            self.model.to("cpu")
            del self.model
            self.closed = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
