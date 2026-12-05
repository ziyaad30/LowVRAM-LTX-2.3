from __future__ import annotations

from typing import Any

from studio.gemma_cache_engine_v23 import LTX23BetaEngine


class LTX23BetaI2VEngine(LTX23BetaEngine):
    """Dedicated LTX-2.3 image-to-video engine.

    The causal video VAE represents the first latent frame with temporal
    stride 1 (rather than the normal stride 8). The I2V engine therefore
    enables the sampler's causal first-frame RoPE correction. T2V keeps its
    already user-validated engine and temporal-positioning setting.
    """

    causal_temporal_positioning = True

    def generate(self, payload: dict[str, Any], settings: dict[str, Any], progress, cancel_event):
        mode = str(payload.get("mode", "i2v")).lower()
        if mode != "i2v":
            raise ValueError("The I2V engine only accepts image-to-video jobs.")
        return super().generate(payload, settings, progress, cancel_event)
