"""Central paths and editable defaults for the standalone Gemma Cache app."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = ROOT / "gemma_cache_settings.json"
UPLOAD_DIR = ROOT / "gemma_cache_uploads"
OUTPUT_DIR = ROOT / "gemma_cache_outputs"

DEFAULT_SETTINGS = {
    "gguf_path": r"C:\Users\User\PycharmProjects\pythonProject\models\diffusion_models\ltx-2.3-22b-distilled-1.1-Q3_K_S.gguf",
    "gemma_model_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\gemma-3-12b-it-Q3_K_S.gguf",
    "connector_path": r"C:\Users\User\PycharmProjects\pythonProject\models\clip\ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
    "video_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_video_vae.safetensors",
    "audio_vae_path": r"C:\Users\User\PycharmProjects\pythonProject\models\vae\ltx-2.3-22b-distilled_audio_vae.safetensors",
}
