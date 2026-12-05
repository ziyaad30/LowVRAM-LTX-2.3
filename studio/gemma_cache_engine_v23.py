from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import time
import uuid
import wave
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from studio.management.settings import OUTPUT_DIR, UPLOAD_DIR

log = logging.getLogger("LTX23GemmaCacheTest")


class LTX23BetaEngine:
    """Isolated LTX-2.3 Studio T2V engine using V2 conditioning and the 2.3 sampler."""

    causal_temporal_positioning = False

    def __init__(self) -> None:
        self._message = "Checking CUDA and configured model files."
        self._ready = False
        self._repo_root = Path(__file__).resolve().parents[1]
        self._output_dir = OUTPUT_DIR

    def _configure_imports(self, settings: dict[str, Any]) -> None:
        # Load this repository's modules under a private package name. This keeps
        # their relative imports working without importing/registering ComfyUI nodes.
        package_name = "_ltx2_studio_gemma_cache_core"
        if package_name not in sys.modules:
            package = ModuleType(package_name)
            package.__path__ = [str(self._repo_root)]
            package.__package__ = package_name
            sys.modules[package_name] = package

    def _core(self, name: str):
        return importlib.import_module(f"_ltx2_studio_gemma_cache_core.{name}")

    def _validate_settings(self, settings: dict[str, Any]) -> None:
        required = (
            "gguf_path",
            "gemma_model_path",
            "connector_path",
            "video_vae_path",
            "audio_vae_path",
        )
        missing = [key for key in required if not str(settings.get(key, "")).strip()]
        if missing:
            raise ValueError(f"Missing model paths: {', '.join(missing)}")

        gguf_name = Path(str(settings["gguf_path"])).stem.casefold()
        if "distilled" not in gguf_name or "dev" in gguf_name:
            raise ValueError(
                "This beta sampler supports the LTX-2.3 Distilled GGUF only. "
                "Select the distilled checkpoint; the Dev GGUF needs its separate 20+ step schedule."
            )

        for key in required:
            path = Path(str(settings[key])).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"{key} not found: {path}")

        self._configure_imports(settings)

        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. CPU inference fallback is disabled.")

        from llama_cpp import llama_cpp as binding
        if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
            raise RuntimeError(
                "The installed llama-cpp-python build is missing "
                "llama_get_gemma3_layer_outputs."
            )

        import av
        import gguf
        import safetensors

        del av, gguf, safetensors

    def is_ready(self, settings: dict[str, Any] | None = None) -> bool:
        if settings is None:
            self._ready = False
            self._message = "Model paths have not been checked."
            return False
        try:
            self._validate_settings(settings)
            self._ready = True
            self._message = (
                "Ready · CUDA and all model files verified. Models load when you click Generate."
            )
        except Exception as exc:
            self._ready = False
            self._message = f"{type(exc).__name__}: {exc}"
        return self._ready

    def status_message(self) -> str:
        return self._message

    def conditioning_cache_status(self) -> dict[str, Any]:
        cache_module = self._core("studio.gemma_cache_runtime.prompt_cache")
        return cache_module.cache_status()

    @staticmethod
    def _check_cancelled(cancel_event, cancelled_error) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise cancelled_error("Generation interrupted by user")

    @staticmethod
    def _report(progress, started, percent, label, step="—", block="—") -> None:
        progress({
            "percent": float(percent),
            "label": label,
            "step": step,
            "block": block,
            "elapsed": f"{time.perf_counter() - started:.1f}s",
        })

    def _load_vae(self, path: str, audio: bool):
        if not audio:
            raise RuntimeError("Video VAE must use the standalone Studio implementation.")
        runtime = self._core("studio.standalone_audio_vae.runtime")
        vae = runtime.StandaloneAudioVAE(path, device="cuda")
        latent_channels = vae.latent_channels
        if latent_channels != 8:
            vae.close()
            raise RuntimeError(
                f"Audio VAE latent channels {latent_channels}; expected 8."
            )
        if vae.latent_dim != 2:
            vae.close()
            raise RuntimeError(
                f"Audio VAE latent rank {vae.latent_dim}; expected 2."
            )
        if not hasattr(vae.first_stage_model, "num_of_latents_from_frames"):
            vae.close()
            raise RuntimeError(
                "Audio VAE does not expose num_of_latents_from_frames()."
            )
        return vae

    def _load_video_vae(self, path: str):
        import torch

        runtime = self._core("studio.standalone_video_vae.runtime")
        # Keep checkpoint weights compact in host RAM; active CUDA modules
        # are still staged in FP32 on GPUs without native BF16 support.
        vae = runtime.StandaloneVideoVAE(
            path,
            allow_tiled_fallback=False,
            cpu_storage_dtype=torch.bfloat16,
        )
        vae.downscale_index_formula = (8, 32, 32)
        return vae

    def _prepare_i2v_video_latent(
        self,
        image_path: str,
        width: int,
        height: int,
        latent_frames: int,
        strength: float,
        video_vae_path: str,
    ):
        import numpy as np
        import torch
        from PIL import Image, ImageOps
        from studio.standalone_runtime.model_management import intermediate_device

        try:
            import scalerack
        except ImportError as exc:
            raise RuntimeError(
                "I2V reference resizing requires the 'scalerack' package. "
                "Install it in the Python environment running this app."
            ) from exc

        upload_root = UPLOAD_DIR.resolve()
        source_path = Path(str(image_path)).expanduser().resolve()
        if not source_path.is_file() or source_path.parent != upload_root:
            raise ValueError("Reference image must be uploaded through this beta app.")

        strength = float(strength)
        if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
            raise ValueError("Image strength must be between 0 and 1.")

        with Image.open(source_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            pixels = torch.from_numpy(
                np.asarray(image, dtype=np.float32).copy() / 255.0
            ).unsqueeze(0)

        # Resize the complete source image with Scalerack's sharp kernel,
        # preserving its aspect ratio. Then center-crop to the exact canvas.
        source_height, source_width = int(pixels.shape[1]), int(pixels.shape[2])
        scale = max(width / source_width, height / source_height)
        resized_width = max(width, int(math.ceil(source_width * scale)))
        resized_height = max(height, int(math.ceil(source_height * scale)))

        if (resized_width, resized_height) != (source_width, source_height):
            image = scalerack.magic_kernel_sharp(
                image,
                width=resized_width,
                height=resized_height,
                version=2021,
            )

        if image.size != (resized_width, resized_height):
            raise RuntimeError(
                f"Scalerack returned {image.size}; expected "
                f"{(resized_width, resized_height)}."
            )

        left = (resized_width - width) // 2
        top = (resized_height - height) // 2
        image = image.crop((left, top, left + width, top + height)).convert("RGB")
        pixels = torch.from_numpy(
            np.asarray(image, dtype=np.float32).copy() / 255.0
        ).unsqueeze(0).clamp_(0.0, 1.0)

        video_vae = self._load_video_vae(video_vae_path)
        try:
            image_latent = video_vae.encode(pixels)
        finally:
            video_vae.close()
            del video_vae
            torch.cuda.empty_cache()

        expected = (1, 128, 1, height // 32, width // 32)
        if tuple(image_latent.shape) != expected:
            raise RuntimeError(
                f"Reference VAE latent shape {tuple(image_latent.shape)}; expected {expected}."
            )
        if not bool(torch.isfinite(image_latent).all().item()):
            raise RuntimeError("Reference VAE latent contains NaN or Inf.")

        # Start from the same empty latent as T2V. Only the encoded first
        # latent frame is injected; later temporal positions remain empty.
        samples = torch.zeros(
            (1, 128, latent_frames, height // 32, width // 32),
            device=intermediate_device(),
            dtype=image_latent.dtype,
        )
        samples[:, :, :image_latent.shape[2]] = image_latent.to(samples.device)
        noise_mask = torch.ones((1, 1, latent_frames, 1, 1), dtype=torch.float32)
        noise_mask[:, :, :image_latent.shape[2]] = 1.0 - strength
        return {
            "samples": samples,
            "noise_mask": noise_mask,
            "downscale_ratio_spacial": 32,
        }

    @staticmethod
    def _save_audio(waveform, sample_rate: int, path: Path) -> None:
        import numpy as np
        import torch

        audio = waveform.detach().to(device="cpu", dtype=torch.float32)
        if audio.ndim != 3 or audio.shape[0] < 1:
            raise RuntimeError(f"Unexpected decoded audio shape: {tuple(audio.shape)}")
        audio = audio[0].transpose(0, 1).contiguous().numpy()
        if audio.shape[1] < 1:
            raise RuntimeError("Audio VAE returned no audio channels.")
        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setnchannels(int(pcm.shape[1]))
            output.setsampwidth(2)
            output.setframerate(int(sample_rate))
            output.writeframes(pcm.tobytes())
        del audio, pcm, torch

    @staticmethod
    def _save_video(images, audio_waveform, audio_sample_rate: int, frame_rate: float, path: Path) -> None:
        saver = importlib.import_module(
            "_ltx2_studio_gemma_cache_core.studio.standalone_video_saver"
        )
        saver.save_video(
            images=images,
            audio_waveform=audio_waveform,
            audio_sample_rate=audio_sample_rate,
            frame_rate=frame_rate,
            destination=path,
        )

    def generate(
        self,
        payload: dict[str, Any],
        settings: dict[str, Any],
        progress: Callable[[dict[str, Any]], None],
        cancel_event,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        self._validate_settings(settings)

        import torch

        gguf_handle = None
        audio_vae = None
        video_vae = None
        video_latent = None
        audio_latent = None
        sampled_video = None
        sampled_audio = None
        video_path = None
        audio_path = None
        output_id = uuid.uuid4().hex

        package = self._core("studio.gemma_cache_runtime.gguf_mmap_v23")
        runtime_module = self._core("studio.standalone_runtime.runtime_model")
        conditioning_module = self._core("studio.gemma_cache_runtime.conditioning_v23")
        sampler_module = self._core("studio.gemma_cache_sampler_v23")

        cancelled_error = sampler_module.LTX2GenerationCancelled

        try:
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt:
                raise ValueError("Enter a prompt first.")
            mode = str(payload.get("mode", "t2v")).lower()
            if mode not in {"t2v", "i2v"}:
                raise ValueError("Generation mode must be t2v or i2v.")

            steps = int(payload.get("steps", sampler_module.distilled_step_count()))
            if steps < 1:
                raise ValueError("Sampling steps must be a positive integer.")
            frame_rate = float(payload.get("frame_rate", 24.0))
            width = int(payload.get("width", 768))
            height = int(payload.get("height", 512))
            if "duration_seconds" in payload:
                duration_seconds = float(payload.get("duration_seconds", 2.0))
                if not math.isfinite(duration_seconds) or not 0.1 <= duration_seconds <= 120:
                    raise ValueError("Duration must be between 0.1 and 120 seconds.")
                frame_intervals = max(1, math.floor((duration_seconds * frame_rate / 8) + 0.5))
                frames = (frame_intervals * 8) + 1
            else:
                frames = int(payload.get("frames", 49))
                duration_seconds = (frames - 1) / frame_rate
            seed = int(payload.get("seed", 0))

            if not 1 <= frame_rate <= 120:
                raise ValueError("Frame rate must be between 1 and 120.")
            if width < 64 or height < 64 or width % 32 or height % 32:
                raise ValueError(f"Invalid output size received: {width}x{height}. Width and height must each be at least 64 and divisible by 32.")
            if frames < 1 or (frames - 1) % 8:
                raise ValueError("Frame count must be 1, 9, 17, 25, 33, 41, 49, etc.")
            if seed < 0:
                raise ValueError("Seed cannot be negative.")

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 1, "Mapping LTX-2.3 GGUF checkpoint")
            gguf_handle = package.LTX23GGUFHandle(str(Path(settings["gguf_path"]).expanduser()))
            runtime_model = runtime_module.LTX2RuntimeModel(trim_interval_blocks=15)
            native_runtime = runtime_module.LTX2NativeRuntime(
                runtime_model,
                gguf_handle,
                "Studio beta runtime · LTX-2.3 V2 conditioning · gated AV block-swap sampler",
            )
            schema = sampler_module.validate_checkpoint_schema(gguf_handle)
            self._report(
                progress, started, 1.5,
                f"Validated LTX-2.3 transformer blocks {schema['blocks_ok']}/48",
            )

            self._check_cancelled(cancel_event, cancelled_error)
            prompt_cache = self._core("studio.gemma_cache_runtime.prompt_cache")
            gemma_path = str(Path(settings["gemma_model_path"]).expanduser())
            projection_path = str(Path(settings["connector_path"]).expanduser())
            gguf_path = str(Path(settings["gguf_path"]).expanduser())

            def encode_prompt():
                self._report(progress, started, 2, "Encoding prompt with Gemma 49-layer V2 features")
                self._report(progress, started, 3, "LTX-2.3 V2 conditioning · CUDA projection and connector blocks; weights CPU-staged/block-swapped")
                return conditioning_module.encode_prompt_v23(
                    prompt=prompt,
                    gemma_path=gemma_path,
                    projection_path=projection_path,
                    gguf_path=gguf_path,
                    gpu_layers=15,
                    gguf_reader=gguf_handle.reader,
                )

            positive, conditioning_cache_hit = prompt_cache.get_or_encode(
                prompt=prompt,
                gemma_path=gemma_path,
                projection_path=projection_path,
                gguf_path=gguf_path,
                gpu_layers=15,
                encoder=encode_prompt,
            )
            if conditioning_cache_hit:
                self._report(progress, started, 3, "Reusing cached prompt conditioning · Gemma and connectors skipped")
            else:
                self._report(progress, started, 3.5, "Prompt conditioning complete · cached in RAM for reuse")
            from studio.standalone_runtime.model_management import collect_runtime_garbage
            collect_runtime_garbage()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 5, "Loading audio VAE and preparing AV latents")
            audio_vae = self._load_vae(
                str(Path(settings["audio_vae_path"]).expanduser()),
                audio=True,
            )
            from standalone_runtime.model_management import intermediate_device
            latent_device = intermediate_device()
            latent_frames = ((frames - 1) // 8) + 1
            if mode == "i2v":
                self._report(progress, started, 5.5, "Encoding reference image with the video VAE")
                video_latent = self._prepare_i2v_video_latent(
                    image_path=str(payload.get("image_path", "")),
                    width=width,
                    height=height,
                    latent_frames=latent_frames,
                    strength=float(payload.get("strength", 1.0)),
                    video_vae_path=str(Path(settings["video_vae_path"]).expanduser()),
                )
            else:
                video_latent = {
                    "samples": torch.zeros(
                        (1, 128, latent_frames, height // 32, width // 32),
                        device=latent_device,
                    ),
                    "downscale_ratio_spacial": 32,
                }
            audio_length = audio_vae.first_stage_model.num_of_latents_from_frames(
                frames,
                frame_rate,
            )
            audio_latent = {
                "samples": torch.zeros(
                    (
                        1,
                        int(audio_vae.latent_channels),
                        int(audio_length),
                        int(audio_vae.first_stage_model.latent_frequency_bins),
                    ),
                    device=latent_device,
                ),
                "type": "audio",
            }
            # The audio VAE is only needed here for latent geometry. Release it
            # before the 48-block sampler, then reload it for waveform decoding.
            audio_vae.close()
            del audio_vae
            audio_vae = None
            collect_runtime_garbage()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 6, "Starting LTX-2.3 AV block-swap sampler")
            def sampler_progress(event):
                progress({
                    **event,
                    "percent": 6.0 + (float(event.get("percent", 0.0)) * 0.76),
                    "elapsed": f"{time.perf_counter() - started:.1f}s",
                })

            sampled_video, sampled_audio = sampler_module.sample_block_swap(
                native_model=native_runtime,
                positive=positive,
                video_template=video_latent,
                audio_template=audio_latent,
                frame_rate=frame_rate,
                seed=seed,
                causal_temporal_positioning=self.causal_temporal_positioning,
                working_set_trim_interval=15,
                cancel_event=cancel_event,
                progress_callback=sampler_progress,
                steps=steps,
            )

            self._check_cancelled(cancel_event, cancelled_error)
            audio_vae = self._load_vae(
                str(Path(settings["audio_vae_path"]).expanduser()),
                audio=True,
            )
            self._report(progress, started, 84, "Decoding audio with the separate audio VAE")
            with torch.inference_mode():
                audio_decoded = audio_vae.decode(sampled_audio["samples"])
            # AudioVAE.decode() already returns channel-first [batch, channels, samples].
            # Keep this layout for VideoComponents; moving the sample axis here
            # makes the channel count equal to the waveform length and breaks PyAV.
            audio_waveform = audio_decoded.to(device="cpu")
            audio_sample_rate = int(audio_vae.first_stage_model.output_sample_rate)
            self._output_dir.mkdir(parents=True, exist_ok=True)
            del audio_decoded
            audio_vae.close()
            del audio_vae
            audio_vae = None
            from standalone_runtime.model_management import collect_runtime_garbage
            collect_runtime_garbage()

            self._check_cancelled(cancel_event, cancelled_error)
            self._report(progress, started, 91, "Loading and decoding video VAE")
            video_vae = self._load_video_vae(
                str(Path(settings["video_vae_path"]).expanduser())
            )
            with torch.inference_mode():
                video_images = video_vae.decode(sampled_video["samples"])
            video_path = self._output_dir / f"{output_id}.mp4"
            self._save_video(
                video_images,
                audio_waveform,
                audio_sample_rate,
                frame_rate,
                video_path,
            )
            del video_images
            video_vae.close()
            del video_vae
            video_vae = None
            from standalone_runtime.model_management import collect_runtime_garbage
            collect_runtime_garbage()

            self._check_cancelled(cancel_event, cancelled_error)
            elapsed = time.perf_counter() - started
            self._report(progress, started, 100, f"Completed in {elapsed:.1f}s", step=f"{steps}/{steps}", block="48/48")
            return {
                "video_url": f"/outputs/{video_path.name}",
                "audio_url": None,
                "elapsed": elapsed,
                "width": width,
                "height": height,
                "frames": frames,
                "frame_rate": frame_rate,
                "duration_seconds": (frames - 1) / frame_rate,
                "seed": seed,
            }
        except Exception:
            for path in (video_path, audio_path):
                if path is not None:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise
        finally:
            if audio_vae is not None:
                try:
                    audio_vae.close()
                except Exception:
                    pass
            if video_vae is not None:
                try:
                    video_vae.close()
                except Exception:
                    pass
            del audio_vae, video_vae
            del video_latent, audio_latent, sampled_video, sampled_audio, gguf_handle
            try:
                from standalone_runtime.model_management import collect_runtime_garbage
                collect_runtime_garbage()
            except Exception:
                log.exception("Standalone runtime cleanup failed")
