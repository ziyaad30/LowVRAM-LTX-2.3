"""Bounded, process-local cache for completed LTX-2.3 prompt conditioning.

Only the final AV context is retained, on CPU. No prompt features or model
weights are persisted. A process restart naturally starts with an empty cache.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import threading
from typing import Any, Callable

_MAX_ENTRIES = 4
_MAX_BYTES = 256 * 1024 * 1024
_LOCK = threading.RLock()
_ENTRIES: OrderedDict[tuple, tuple[Any, int]] = OrderedDict()
_TOTAL_BYTES = 0
_HITS = 0
_MISSES = 0


def _model_signature(path: str) -> tuple[str, int, int]:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return str(resolved).casefold(), int(stat.st_size), int(stat.st_mtime_ns)


def _map_tensors(value: Any, device: str) -> Any:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, non_blocking=False).contiguous()
    if isinstance(value, dict):
        return {key: _map_tensors(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_map_tensors(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_tensors(item, device) for item in value)
    return value


def _tensor_bytes(value: Any) -> int:
    import torch

    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def get_or_encode(
    prompt: str,
    gemma_path: str,
    projection_path: str,
    gguf_path: str,
    gpu_layers: int,
    encoder: Callable[[], Any],
) -> tuple[Any, bool]:
    """Return CUDA conditioning and whether it came from the process cache."""
    global _TOTAL_BYTES, _HITS, _MISSES

    key = (
        str(prompt),
        _model_signature(gemma_path),
        _model_signature(projection_path),
        _model_signature(gguf_path),
        int(gpu_layers),
    )
    with _LOCK:
        cached = _ENTRIES.get(key)
        if cached is not None:
            _ENTRIES.move_to_end(key)
            _HITS += 1
            return _map_tensors(cached[0], "cuda"), True
        _MISSES += 1

    # The app serializes generation jobs. Do expensive Gemma/connector work
    # outside the cache lock so status polling remains responsive.
    result = encoder()
    cpu_value = _map_tensors(result, "cpu")
    size_bytes = _tensor_bytes(cpu_value)
    if 0 < size_bytes <= _MAX_BYTES:
        with _LOCK:
            # Recheck in case another caller populated the same key meanwhile.
            existing = _ENTRIES.get(key)
            if existing is None:
                while _ENTRIES and (
                    len(_ENTRIES) >= _MAX_ENTRIES
                    or _TOTAL_BYTES + size_bytes > _MAX_BYTES
                ):
                    _, (_, removed_bytes) = _ENTRIES.popitem(last=False)
                    _TOTAL_BYTES -= removed_bytes
                _ENTRIES[key] = (cpu_value, size_bytes)
                _TOTAL_BYTES += size_bytes
    return result, False


def cache_status() -> dict[str, int | str]:
    with _LOCK:
        return {
            "storage": "RAM only; cleared when app process exits",
            "entries": len(_ENTRIES),
            "memory_mb": round(_TOTAL_BYTES / (1024 * 1024), 1),
            "hits": _HITS,
            "misses": _MISSES,
            "max_entries": _MAX_ENTRIES,
            "max_memory_mb": _MAX_BYTES // (1024 * 1024),
        }
