# Gemma Cache — New Repository Migration

## Objective

Move the working Gemma Cache application into a **separate repository**. Preserve the current T2V and I2V behavior. Do not modify the existing working app during migration.

The new repository root contains the app entry point, dependency list, and a small `.gitignore` protecting runtime data:
- `gemma_cache_app.py`
- `requirements.txt`
- `.gitignore`

All implementation code, configuration, runtime packages, templates, and static assets belong under `studio/`.

## Required repository structure

This is the complete known runtime source set, not just the main engine files.

```text
new-repo/
├── gemma_cache_app.py
├── requirements.txt
└── studio/
    ├── __init__.py
    ├── gguf_mmap.py
    ├── gemma_cache_engine_v23.py
    ├── gemma_cache_i2v_engine_v23.py
    ├── gemma_cache_sampler_v23.py
    ├── gemma_cache_quant_linear.py
    ├── gemma_cache_kquant_kernels.py
    ├── management/
    │   ├── __init__.py
    │   └── settings.py
    ├── gemma_cache_runtime/
    │   ├── __init__.py
    │   ├── conditioning_v23.py
    │   ├── embeddings_connector.py
    │   ├── gguf_mmap_v23.py
    │   └── prompt_cache.py
    ├── standalone_runtime/
    │   ├── __init__.py
    │   ├── embeddings_connector.py
    │   ├── model_management.py
    │   ├── primitives.py
    │   ├── rope.py
    │   └── runtime_model.py
    ├── standalone_video_vae/
    │   ├── __init__.py
    │   ├── LICENSE
    │   ├── NOTICE.md
    │   ├── causal_conv3d.py
    │   ├── causal_video_autoencoder.py
    │   ├── conv_nd_factory.py
    │   ├── dual_conv3d.py
    │   ├── pixel_norm.py
    │   └── runtime.py
    ├── standalone_audio_vae/
    │   ├── __init__.py
    │   ├── audio.py
    │   ├── audio_vae.py
    │   ├── causal_audio_autoencoder.py
    │   ├── distributions.py
    │   ├── pixel_norm.py
    │   ├── runtime.py
    │   ├── symmetric_patchifier.py
    │   └── vocoder.py
    ├── standalone_video_saver/
    │   ├── __init__.py
    │   └── video_saver.py
    ├── templates/
    │   └── gemma_cache_index.html
    └── static/
        ├── gemma_cache_app.js
        └── gemma_cache_style.css
```

## 1. Preserve working generation behavior

- [x] Move both engines: T2V `gemma_cache_engine_v23.py` and I2V `gemma_cache_i2v_engine_v23.py`.
- [ ] Preserve the dedicated I2V engine class and `causal_temporal_positioning = True`; T2V behavior remains unchanged.
- [ ] Preserve the shared sampler, quantized linear layer, and Triton K-quant kernels.
- [ ] Preserve Tile-8 dispatch and the existing small-token fallback.
- [ ] Preserve the shared T2V/I2V prompt-conditioning cache.
- [ ] Preserve current sampler equations, VAE behavior, image-strength behavior, and generation defaults. No optimization or refactoring during the move.

## 2. Move all required runtime code and assets

- [x] Include the runtime packages and assets in the structure above.
- [x] Move repository-root `gguf_mmap.py` to `studio/gguf_mmap.py`; `gemma_cache_runtime/gguf_mmap_v23.py` subclasses it.
- [x] Include the complete standalone video VAE, audio VAE, runtime, and video saver packages.
- [x] Include the Gemma runtime files, especially `prompt_cache.py`.
- [x] Include the Flask HTML template, JavaScript, and CSS.
- [ ] Preserve the video VAE `LICENSE` and `NOTICE.md`.
- [ ] Do not introduce a ComfyUI runtime or node dependency.

## 3. Repair package imports and Flask paths

- [x] Add `__init__.py` files for the `studio` package and package directories.
- [x] Update root app imports to use `studio.*` (for example, `from studio.gemma_cache_engine_v23 import ...`).
- [x] Update the I2V engine's base-engine import for the new package layout.
- [x] Update `gemma_cache_runtime/gguf_mmap_v23.py` to import `studio.gguf_mmap` correctly.
- [ ] Verify the engine's private dynamic-import namespace resolves the new repository's `studio.*` modules.
- [x] Configure Flask template and static directories explicitly as `studio/templates` and `studio/static`.

## 4. Centralize configuration and data paths

Use `studio/management/settings.py` for model/environment path defaults and shared runtime configuration. Do not scatter machine-specific paths through the app, engines, or sampler.

- [ ] Keep model paths editable for the local environment.
- [ ] Store editable settings JSON in the repository root at runtime; do not commit user settings.
- [x] Define shared absolute paths for reference uploads and generated video outputs.
- [x] Make the Flask app and both engines use those exact same paths.
- [x] Ensure I2V upload validation checks the directory used by the Flask upload endpoint.
- [x] Ensure generated videos are written to the directory served by Flask's `/outputs/<filename>` route.
- [x] Keep uploads, outputs, cache data, and settings out of source control with the root `.gitignore`.

**Critical relocation bug:** today the app and engines are all inside `studio/`, so paths based on each file's `Path(__file__).parent` happen to agree. In the new layout the app is at the repository root while engines remain in `studio/`. If those paths are left unchanged, upload and output directories will diverge. I2V image validation can fail, and generated videos may not be found by the app. Resolve this centrally before testing.

## 5. Build correct installation instructions

- [ ] Create a complete `requirements.txt` for ordinary Python dependencies used by the app/runtime (including Flask, NumPy, GGUF, safetensors, Pillow, PyAV, psutil, pynvml, and einops where required).
- [ ] Include Scalerack installation because the current I2V reference resize uses `scalerack.magic_kernel_sharp`.
- [ ] Document the compatible Python, PyTorch/CUDA, and Triton versions.
- [ ] Document the required custom `llama-cpp-python` build and its Gemma layer-output callback. A stock wheel without that callback is not compatible.
- [ ] Keep custom CUDA PyTorch and the custom llama wheel out of a generic dependency install that could overwrite them. State the safe installation order explicitly.
- [ ] Verify imports and startup in a clean environment.

## 6. New-repository verification

- [ ] Launch from repository root with `python gemma_cache_app.py`.
- [ ] Verify status/health checks detect CUDA, model files, and the required custom llama binding.
- [ ] Verify the UI, JavaScript, CSS, settings load/save, system monitor, job cancellation, upload endpoint, and output route.
- [ ] Run a short T2V generation and confirm the resulting video is playable.
- [ ] Upload an I2V reference image and confirm the engine validates the same shared upload directory.
- [ ] Run a short I2V generation and confirm the output is playable.
- [ ] Confirm both modes share prompt-cache behavior.
- [ ] Confirm both modes use the existing Tile-8 dispatch.
- [ ] Confirm the Scalerack sharp resize path works for I2V.
- [ ] Confirm runtime files are written only to configured upload/output/settings locations.
- [ ] Compare results and settings against the current working app.
- [ ] Perform all migration testing in the new repository. Keep the existing repository/app unchanged.

## Migration order

1. Create the new repository with the required root layout.
2. Copy the complete source tree and assets.
3. Centralize configuration and shared runtime paths.
4. Repair imports and Flask asset/template paths.
5. Build and verify installation instructions.
6. Run T2V and I2V smoke tests, then compare behavior with the existing app.

**Do not remove files just because they appear to be helpers. Do not rewrite working internals. The migration is complete only after both T2V and I2V pass in the new repository.**
