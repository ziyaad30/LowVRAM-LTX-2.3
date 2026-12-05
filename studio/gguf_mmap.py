"""Read-only, memory-mapped GGUF inspection for the native LTX-2 loader."""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

try:
    import gguf
except ImportError as exc:
    raise ImportError(
        "ComfyUI-LTX2-Native requires the 'gguf' package. "
        "Install it with: python -m pip install gguf"
    ) from exc


EXPECTED = {
    "blocks": 48,
    "video_dim": 4096,
    "audio_dim": 2048,
    "video_ffn": 16384,
    "audio_ffn": 8192,
    "video_heads": 32,
    "video_head_dim": 128,
    "audio_heads": 32,
    "audio_head_dim": 64,
}


def _field_string(reader: Any, name: str):
    field = reader.get_field(name)
    if field is None:
        return None
    try:
        return str(field.parts[field.data[-1]], encoding="utf-8")
    except Exception:
        return None


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    ggml_type: str
    nbytes: int


class LTX2GGUFHandle:
    """Owns a GGUFReader and its mmap-backed tensor directory."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self.file_size = os.path.getsize(self.path)
        if self.file_size < 32:
            raise ValueError("File is too small to be a valid GGUF checkpoint")

        # GGUFReader uses mmap-backed arrays. Keep this reader alive; never copy
        # tensor.data into a second, full-checkpoint allocation.
        self.reader = gguf.GGUFReader(self.path)
        self.version = int(getattr(self.reader, "version", 0))
        self.architecture = _field_string(self.reader, "general.architecture")
        self.tensor_map = {}
        type_counts = Counter()
        infos = []

        for tensor in self.reader.tensors:
            name = str(tensor.name)
            if name in self.tensor_map:
                raise ValueError(f"Duplicate GGUF tensor name: {name}")
            shape = tuple(int(x) for x in tensor.shape)
            type_name = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
            data = getattr(tensor, "data", None)
            nbytes = int(getattr(data, "nbytes", 0))
            info = TensorInfo(name, shape, str(type_name), nbytes)
            self.tensor_map[name] = (tensor, info)
            type_counts[str(type_name)] += 1
            infos.append(info)

        self.tensor_count = len(infos)
        self.type_counts = dict(sorted(type_counts.items()))
        self.infos = tuple(infos)
        self._validate_ltx2()

    def _require(self, name: str, shape=None):
        item = self.tensor_map.get(name)
        if item is None:
            # GGUF exporters do not always preserve the original ComfyUI /
            # Diffusers parameter names. Report a compact set of real names
            # from this checkpoint so the mapping can be corrected safely.
            tokens = [part.lower() for part in name.replace(".", "_").split("_") if part]
            scored = []
            for candidate in self.tensor_map:
                lower = candidate.lower()
                score = sum(token in lower for token in tokens)
                if score:
                    scored.append((score, candidate))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            suggestions = [candidate for _, candidate in scored[:24]]
            if not suggestions:
                suggestions = list(self.tensor_map)[:24]
            details = "\\n".join(f"  - {candidate}" for candidate in suggestions)
            raise ValueError(
                f"Required LTX-2 tensor is missing: {name}\\n"
                f"GGUF architecture: {self.architecture or '<absent>'} | "
                f"tensor count: {self.tensor_count}\\n"
                "Closest tensor names found in this checkpoint:\\n"
                f"{details}"
            )
        info = item[1]
        if shape is not None and info.shape != tuple(shape):
            raise ValueError(
                f"{name}: checkpoint shape {info.shape}; expected {tuple(shape)}"
            )
        return info

    def _validate_ltx2(self):
        names = self.tensor_map
        block_ids = set()
        pattern = re.compile(r"^transformer_blocks\.(\d+)\.")
        for name in names:
            match = pattern.match(name)
            if match:
                block_ids.add(int(match.group(1)))

        expected_blocks = set(range(EXPECTED["blocks"]))
        if block_ids != expected_blocks:
            raise ValueError(
                "Not the expected 48-block LTX-2 transformer: "
                f"found {len(block_ids)} block indices"
            )

        # Distinguish the joint audio/video transformer from image-only LTX.
        self._require("audio_adaln_single.linear.weight")
        self._require("patchify_proj.weight")
        self._require("audio_patchify_proj.weight")

        self._require(
            "transformer_blocks.0.attn1.to_q.weight",
            (EXPECTED["video_dim"], EXPECTED["video_dim"]),
        )
        self._require(
            "transformer_blocks.0.audio_attn1.to_q.weight",
            (EXPECTED["audio_dim"], EXPECTED["audio_dim"]),
        )
        self._require(
            "transformer_blocks.0.ff.net.0.proj.weight",
            (EXPECTED["video_dim"], EXPECTED["video_ffn"]),
        )
        self._require(
            "transformer_blocks.0.audio_ff.net.0.proj.weight",
            (EXPECTED["audio_dim"], EXPECTED["audio_ffn"]),
        )
        self._require(
            "transformer_blocks.0.scale_shift_table",
            (EXPECTED["video_dim"], 6),
        )
        self._require(
            "transformer_blocks.0.audio_scale_shift_table",
            (EXPECTED["audio_dim"], 6),
        )

        # The pruned checkpoint can omit general.architecture. The tensor
        # signature above is authoritative for this supported model variant.
        self.is_pruned_metadata = self.architecture is None

    def summary(self):
        lines = [
            "LTX-2 NATIVE GGUF | HEADER-ONLY / MMAP",
            f"File: {os.path.basename(self.path)}",
            f"Size: {self.file_size / (1024 ** 3):.3f} GiB",
            f"GGUF version: {self.version}",
            f"Architecture metadata: {self.architecture or '<absent; tensor signature validated>'}",
            f"Tensors: {self.tensor_count}",
            "Transformer blocks: 48/48",
            "Geometry: video=4096, audio=2048, heads=32, head_dim=128/64",
            "Weight payloads copied: NO",
            "Full checkpoint allocated in RAM/VRAM: NO",
            "Quantization inventory:",
        ]
        for name, count in self.type_counts.items():
            lines.append(f"  {name}: {count}")
        lines.append("Validation: PASS")
        return "\n".join(lines)

    def tensor_info(self, name: str):
        return self.tensor_map[name][1]


    def tensor_data(self, name: str):
        """Return the tensor's original mmap-backed storage array.

        This is a zero-copy accessor: it returns GGUFReader's existing array
        directly. It does not call tobytes(), copy(), astype(), or convert the
        tensor to a Torch tensor. Keep this handle alive while using the
        returned array, and treat the storage as read-only.
        """
        try:
            tensor, info = self.tensor_map[name]
        except KeyError as exc:
            raise KeyError(f"GGUF tensor not found: {name}") from exc

        data = getattr(tensor, "data", None)
        if data is None:
            raise RuntimeError(f"GGUF tensor has no mapped storage: {name}")

        actual_nbytes = int(getattr(data, "nbytes", -1))
        if actual_nbytes != info.nbytes:
            raise RuntimeError(
                f"GGUF storage size changed for {name}: "
                f"directory={info.nbytes}, array={actual_nbytes}"
            )
        return data

    def iter_tensor_data(self, names=None):
        """Yield (name, TensorInfo, mmap-backed array) without materialising data.

        When names is supplied, iteration follows that sequence and fails on
        the first missing tensor. With no names, tensors are yielded in GGUF
        directory order.
        """
        selected = self.infos if names is None else names
        for item in selected:
            name = item.name if isinstance(item, TensorInfo) else str(item)
            info = self.tensor_info(name)
            yield name, info, self.tensor_data(name)
