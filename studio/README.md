# LowVRAM LTX-2.3 — Gemma Cache App

Standalone Flask application for LTX-2.3 Distilled text-to-video (T2V) and image-to-video (I2V).

## Start

Activate the Python environment containing compatible CUDA PyTorch, Triton, and the custom llama-cpp-python build, then run from the repository root:

```bash
python -m pip install -r requirements.txt
python gemma_cache_app.py
```

Open http://127.0.0.1:7862.

## Layout and runtime data

- `gemma_cache_app.py` — root Flask entry point.
- `studio/` — engines, sampler, kernels, conditioning, VAE runtimes, writer, and UI assets.
- `gemma_cache_settings.json` — created at the repository root when settings are saved.
- `gemma_cache_uploads/` and `gemma_cache_outputs/` — shared root-level runtime directories.

Edit model paths in the app settings. Default paths in `studio/management/settings.py` reflect the original Windows development machine and should be changed for other installations.

## Dependencies

Install ordinary Python packages from `requirements.txt`. Install compatible CUDA PyTorch and Triton separately, followed by the custom `llama-cpp-python` build exposing `llama_get_gemma3_layer_outputs`. A stock wheel without this callback is incompatible. Do not let generic dependency installation overwrite those custom packages.

I2V sharp reference resizing requires Scalerack (`scalerack.magic_kernel_sharp`).

## Preserved pipeline

T2V and I2V share the existing sampler, Tile-8 K-quant dispatch and small-token fallback, prompt-conditioning cache, video/audio VAEs, and MP4 writer. I2V retains its dedicated engine and causal temporal positioning. No ComfyUI runtime is required.

The standalone video VAE retains its GPL-3.0 license and attribution in `standalone_video_vae/LICENSE` and `standalone_video_vae/NOTICE.md`.
