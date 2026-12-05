"""Standalone device and CUDA cache lifecycle for LTX-2 Studio.

Studio owns and closes every model it loads. Unlike ComfyUI, it has no global
model-patcher registry to unload. Intermediate latent tensors stay on CPU by
default; model inference remains explicitly CUDA-only.
"""
from __future__ import annotations

import gc
import torch


def intermediate_device(*, gpu_only: bool = False) -> torch.device:
    """Match ComfyUI's intermediate_device policy for supported Studio modes."""
    if gpu_only:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU inference fallback is disabled.")
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def release_cuda_cache(*, synchronize: bool = True) -> None:
    """Release unused CUDA allocator blocks after Studio-owned models are closed."""
    if not torch.cuda.is_available():
        return
    if synchronize:
        torch.cuda.synchronize()
    torch.cuda.empty_cache()
    ipc_collect = getattr(torch.cuda, "ipc_collect", None)
    if callable(ipc_collect):
        ipc_collect()


def collect_runtime_garbage(*, release_cuda: bool = True) -> None:
    """Collect Python-owned objects, then optionally release unused CUDA cache."""
    gc.collect()
    if release_cuda:
        release_cuda_cache()
