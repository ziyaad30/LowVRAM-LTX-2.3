"""Standalone runtime containers for Studio's mmap-backed LTX-2 sampler.

This module deliberately does not construct ComfyUI's LTXAV module tree. Studio's
block-swap sampler reads the GGUF checkpoint directly and only needs a runtime
handle plus a lightweight working-set trimmer.
"""
from __future__ import annotations


class LTX2WorkingSetTrimmer:
    """Trim pageable CPU working-set pages as streamed GGUF blocks are consumed."""

    def __init__(self, interval: int = 15):
        import threading

        self.interval = max(1, min(48, int(interval)))
        self.completed = 0
        self.lock = threading.Lock()
        self.trim_count = 0
        self.last_error = None

    def __call__(self, module=None, inputs=None, output=None) -> None:
        with self.lock:
            self.completed += 1
            if self.completed % self.interval:
                return
            self.trim()

    def trim(self) -> bool:
        import gc
        import os

        gc.collect()
        if os.name != "nt":
            self.last_error = "Windows working-set trim unavailable on this platform"
            return False
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            process = kernel32.GetCurrentProcess()
            psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
            psapi.EmptyWorkingSet.restype = ctypes.c_int
            if not psapi.EmptyWorkingSet(process):
                code = ctypes.get_last_error()
                raise OSError(code, ctypes.FormatError(code))
            self.trim_count += 1
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return False


class LTX2RuntimeModel:
    """Minimal lifecycle object for the direct GGUF block-swap execution path."""

    def __init__(self, trim_interval_blocks: int = 15):
        self._ltx2_working_set_trimmer = LTX2WorkingSetTrimmer(
            interval=trim_interval_blocks
        )


class LTX2NativeRuntime:
    """Container retaining the GGUF mmap and Studio's lightweight runtime state."""

    def __init__(self, model, handle, report: str = ""):
        self.model = model
        self.handle = handle
        self.report = report
