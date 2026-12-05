"""Beta-only GGUF handle for the LTX-2.3 cross-attention-AdaLN checkpoint.

The production LTX2GGUFHandle remains unchanged. This subclass uses the same
zero-copy mmap reader but validates the beta checkpoint's 9-row AV AdaLN tables.
"""
from __future__ import annotations

import re

from ..gguf_mmap import EXPECTED, LTX2GGUFHandle


class LTX23GGUFHandle(LTX2GGUFHandle):
    """Read-only mmap handle with strict LTX-2.3 beta tensor-signature checks."""

    def _validate_ltx2(self):
        block_ids = set()
        pattern = re.compile(r"^transformer_blocks\.(\d+)\.")
        for name in self.tensor_map:
            match = pattern.match(name)
            if match:
                block_ids.add(int(match.group(1)))

        if block_ids != set(range(EXPECTED["blocks"])):
            raise ValueError(
                "Not the expected 48-block LTX-2.3 transformer: "
                f"found {len(block_ids)} block indices"
            )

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
            (EXPECTED["video_dim"], 9),
        )
        self._require(
            "transformer_blocks.0.audio_scale_shift_table",
            (EXPECTED["audio_dim"], 9),
        )
        self._require(
            "transformer_blocks.0.prompt_scale_shift_table",
            (EXPECTED["video_dim"], 2),
        )
        self._require(
            "transformer_blocks.0.audio_prompt_scale_shift_table",
            (EXPECTED["audio_dim"], 2),
        )
        self.is_pruned_metadata = self.architecture is None
