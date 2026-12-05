"""Production Q3_K/Q5_K Triton kernels ported from validated LTX-2 diagnostics."""
from __future__ import annotations
# Keep Triton optional at package-import time. JIT kernels must be module globals.
try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _ltx2_fused_kquant_matvec(
        weights_ptr,
        vector_ptr,
        output_ptr,
        columns: _tl.constexpr,
        blocks_per_row: _tl.constexpr,
        quant_kind: _tl.constexpr,
        block_bytes: _tl.constexpr,
        TILE: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        col = _tl.arange(0, TILE)
        block_index = col // 256
        in_block = col % 256
        row_base = row * blocks_per_row * block_bytes
        block_base = row_base + block_index * block_bytes

        if quant_kind == 11:  # Q3_K
            group = in_block // 16
            lane = in_block % 16

            ql_byte = _tl.load(
                weights_ptr + block_base + 32 + (group // 8) * 32 + (group % 2) * 16 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> (((group // 2) % 4) * 2)) & 3

            hmask_byte = _tl.load(
                weights_ptr + block_base + lane + (group % 2) * 16
            ).to(_tl.int32)
            qh = ((hmask_byte >> (group // 2)) & 1) ^ 1

            low_byte = _tl.load(
                weights_ptr + block_base + 96 + (group % 8)
            ).to(_tl.int32)
            high_byte = _tl.load(
                weights_ptr + block_base + 104 + (group % 4)
            ).to(_tl.int32)
            low_scale = (low_byte >> ((group // 8) * 4)) & 15
            high_scale = (high_byte >> ((group // 4) * 2)) & 3
            scale = (low_scale | (high_scale << 4)) - 32

            d_lo = _tl.load(weights_ptr + block_base + 108).to(_tl.int32)
            d_hi = _tl.load(weights_ptr + block_base + 109).to(_tl.int32)
            d_bits = d_lo | (d_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * (ql - (qh << 2)).to(_tl.float32)

        else:  # Q5_K
            group = in_block // 32
            lane = in_block % 32

            ql_byte = _tl.load(
                weights_ptr + block_base + 48 + (group // 2) * 32 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> ((group % 2) * 4)) & 15

            qh_byte = _tl.load(
                weights_ptr + block_base + 16 + lane
            ).to(_tl.int32)
            qh = (qh_byte >> group) & 1
            q = ql | (qh << 4)

            dscale_byte = _tl.load(
                weights_ptr + block_base + 4 + (group % 4)
            ).to(_tl.int32)
            mscale_byte = _tl.load(
                weights_ptr + block_base + 8 + (group % 4)
            ).to(_tl.int32)
            mixed_byte = _tl.load(
                weights_ptr + block_base + 12 + (group % 4)
            ).to(_tl.int32)
            direct_scale = dscale_byte & 63
            direct_min = mscale_byte & 63
            packed_scale = (mixed_byte & 15) | ((dscale_byte >> 2) & 48)
            packed_min = (mixed_byte >> 4) | ((mscale_byte >> 2) & 48)
            scale = _tl.where(group < 4, direct_scale, packed_scale)
            minimum = _tl.where(group < 4, direct_min, packed_min)

            d0_lo = _tl.load(weights_ptr + block_base).to(_tl.int32)
            d0_hi = _tl.load(weights_ptr + block_base + 1).to(_tl.int32)
            dm_lo = _tl.load(weights_ptr + block_base + 2).to(_tl.int32)
            dm_hi = _tl.load(weights_ptr + block_base + 3).to(_tl.int32)
            d_bits = d0_lo | (d0_hi << 8)
            dm_bits = dm_lo | (dm_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            dmin = dm_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * q.to(_tl.float32) - dmin * minimum.to(_tl.float32)

        x = _tl.load(vector_ptr + col)
        product = decoded * x
        result = _tl.sum(product, axis=0)
        _tl.store(output_ptr + row, result)

    @_triton.jit
    def _ltx2_fused_kquant_matvec_batch(
        weights_ptr,
        input_ptr,
        output_ptr,
        columns: _tl.constexpr,
        blocks_per_row: _tl.constexpr,
        quant_kind: _tl.constexpr,
        block_bytes: _tl.constexpr,
        rows: _tl.constexpr,
        TILE: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        batch_index = _tl.program_id(1)
        col = _tl.arange(0, TILE)
        block_index = col // 256
        in_block = col % 256
        row_base = row * blocks_per_row * block_bytes
        block_base = row_base + block_index * block_bytes

        if quant_kind == 11:  # Q3_K
            group = in_block // 16
            lane = in_block % 16

            ql_byte = _tl.load(
                weights_ptr + block_base + 32 + (group // 8) * 32 + (group % 2) * 16 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> (((group // 2) % 4) * 2)) & 3

            hmask_byte = _tl.load(
                weights_ptr + block_base + lane + (group % 2) * 16
            ).to(_tl.int32)
            qh = ((hmask_byte >> (group // 2)) & 1) ^ 1

            low_byte = _tl.load(
                weights_ptr + block_base + 96 + (group % 8)
            ).to(_tl.int32)
            high_byte = _tl.load(
                weights_ptr + block_base + 104 + (group % 4)
            ).to(_tl.int32)
            low_scale = (low_byte >> ((group // 8) * 4)) & 15
            high_scale = (high_byte >> ((group // 4) * 2)) & 3
            scale = (low_scale | (high_scale << 4)) - 32

            d_lo = _tl.load(weights_ptr + block_base + 108).to(_tl.int32)
            d_hi = _tl.load(weights_ptr + block_base + 109).to(_tl.int32)
            d_bits = d_lo | (d_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * (ql - (qh << 2)).to(_tl.float32)

        else:  # Q5_K
            group = in_block // 32
            lane = in_block % 32

            ql_byte = _tl.load(
                weights_ptr + block_base + 48 + (group // 2) * 32 + lane
            ).to(_tl.int32)
            ql = (ql_byte >> ((group % 2) * 4)) & 15

            qh_byte = _tl.load(
                weights_ptr + block_base + 16 + lane
            ).to(_tl.int32)
            qh = (qh_byte >> group) & 1
            q = ql | (qh << 4)

            dscale_byte = _tl.load(
                weights_ptr + block_base + 4 + (group % 4)
            ).to(_tl.int32)
            mscale_byte = _tl.load(
                weights_ptr + block_base + 8 + (group % 4)
            ).to(_tl.int32)
            mixed_byte = _tl.load(
                weights_ptr + block_base + 12 + (group % 4)
            ).to(_tl.int32)
            direct_scale = dscale_byte & 63
            direct_min = mscale_byte & 63
            packed_scale = (mixed_byte & 15) | ((dscale_byte >> 2) & 48)
            packed_min = (mixed_byte >> 4) | ((mscale_byte >> 2) & 48)
            scale = _tl.where(group < 4, direct_scale, packed_scale)
            minimum = _tl.where(group < 4, direct_min, packed_min)

            d0_lo = _tl.load(weights_ptr + block_base).to(_tl.int32)
            d0_hi = _tl.load(weights_ptr + block_base + 1).to(_tl.int32)
            dm_lo = _tl.load(weights_ptr + block_base + 2).to(_tl.int32)
            dm_hi = _tl.load(weights_ptr + block_base + 3).to(_tl.int32)
            d_bits = d0_lo | (d0_hi << 8)
            dm_bits = dm_lo | (dm_hi << 8)
            d = d_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            dmin = dm_bits.to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
            decoded = d * scale.to(_tl.float32) * q.to(_tl.float32) - dmin * minimum.to(_tl.float32)

        x = _tl.load(input_ptr + batch_index * columns + col)
        product = decoded * x
        result = _tl.sum(product, axis=0)
        _tl.store(output_ptr + batch_index * rows + row, result)



    @_triton.jit
    def _ltx2_fused_kquant_tiled_batch(
        weights_ptr, input_ptr, output_ptr,
        columns: _tl.constexpr, blocks_per_row: _tl.constexpr,
        quant_kind: _tl.constexpr, block_bytes: _tl.constexpr,
        rows: _tl.constexpr, token_count: _tl.constexpr,
        TILE_TOKENS: _tl.constexpr,
    ):
        row = _tl.program_id(0)
        tokens = _tl.program_id(1) * TILE_TOKENS + _tl.arange(0, TILE_TOKENS)
        lane = _tl.arange(0, 256)
        accum = _tl.full((TILE_TOKENS,), 0.0, _tl.float32)
        row_base = row * blocks_per_row * block_bytes
        for block_index in range(blocks_per_row):
            block_base = row_base + block_index * block_bytes
            if quant_kind == 11:
                group = lane // 16
                sublane = lane % 16
                ql_byte = _tl.load(weights_ptr + block_base + 32 + (group // 8) * 32 + (group % 2) * 16 + sublane).to(_tl.int32)
                ql = (ql_byte >> (((group // 2) % 4) * 2)) & 3
                hmask_byte = _tl.load(weights_ptr + block_base + sublane + (group % 2) * 16).to(_tl.int32)
                qh = ((hmask_byte >> (group // 2)) & 1) ^ 1
                low_byte = _tl.load(weights_ptr + block_base + 96 + (group % 8)).to(_tl.int32)
                high_byte = _tl.load(weights_ptr + block_base + 104 + (group % 4)).to(_tl.int32)
                scale = ((low_byte >> ((group // 8) * 4)) & 15) | (((high_byte >> ((group // 4) * 2)) & 3) << 4)
                scale = scale - 32
                d_lo = _tl.load(weights_ptr + block_base + 108).to(_tl.int32)
                d_hi = _tl.load(weights_ptr + block_base + 109).to(_tl.int32)
                d = (d_lo | (d_hi << 8)).to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
                decoded = d * scale.to(_tl.float32) * (ql - (qh << 2)).to(_tl.float32)
            else:
                group = lane // 32
                sublane = lane % 32
                ql_byte = _tl.load(weights_ptr + block_base + 48 + (group // 2) * 32 + sublane).to(_tl.int32)
                ql = (ql_byte >> ((group % 2) * 4)) & 15
                qh_byte = _tl.load(weights_ptr + block_base + 16 + sublane).to(_tl.int32)
                q = ql | (((qh_byte >> group) & 1) << 4)
                ds = _tl.load(weights_ptr + block_base + 4 + (group % 4)).to(_tl.int32)
                ms = _tl.load(weights_ptr + block_base + 8 + (group % 4)).to(_tl.int32)
                mix = _tl.load(weights_ptr + block_base + 12 + (group % 4)).to(_tl.int32)
                scale = _tl.where(group < 4, ds & 63, (mix & 15) | ((ds >> 2) & 48))
                minimum = _tl.where(group < 4, ms & 63, (mix >> 4) | ((ms >> 2) & 48))
                d0 = _tl.load(weights_ptr + block_base).to(_tl.int32)
                d1 = _tl.load(weights_ptr + block_base + 1).to(_tl.int32)
                m0 = _tl.load(weights_ptr + block_base + 2).to(_tl.int32)
                m1 = _tl.load(weights_ptr + block_base + 3).to(_tl.int32)
                d = (d0 | (d1 << 8)).to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
                dmin = (m0 | (m1 << 8)).to(_tl.uint16).to(_tl.float16, bitcast=True).to(_tl.float32)
                decoded = d * scale.to(_tl.float32) * q.to(_tl.float32) - dmin * minimum.to(_tl.float32)
            x = _tl.load(
                input_ptr + tokens[:, None] * columns + block_index * 256 + lane[None, :],
                mask=tokens[:, None] < token_count, other=0.0,
            )
            accum += _tl.sum(x * decoded[None, :], axis=1)
        _tl.store(output_ptr + tokens * rows + row, accum, mask=tokens < token_count)

    _LTX2_FUSED_KQUANT_KERNEL = _ltx2_fused_kquant_matvec
    _LTX2_FUSED_KQUANT_BATCH_KERNEL = _ltx2_fused_kquant_matvec_batch
    _LTX2_FUSED_KQUANT_TILED_KERNEL = _ltx2_fused_kquant_tiled_batch
except Exception:
    _LTX2_FUSED_KQUANT_KERNEL = None
    _LTX2_FUSED_KQUANT_BATCH_KERNEL = None
    _LTX2_FUSED_KQUANT_TILED_KERNEL = None



def _fused_kquant_linear(packed_weights, input_matrix, output_matrix, rows, columns, blocks_per_row, quant_kind, block_bytes):
    """Apply packed Q3_K/Q5_K weights to [tokens, in_features] with Triton."""
    if _LTX2_FUSED_KQUANT_BATCH_KERNEL is None:
        raise RuntimeError("Triton packed K-quant batched kernel is unavailable.")
    if input_matrix.ndim != 2 or output_matrix.ndim != 2:
        raise ValueError("Input and output must be two-dimensional token matrices.")
    if input_matrix.shape[1] != columns:
        raise ValueError(f"Expected {columns} input features, got {input_matrix.shape[1]}")
    if output_matrix.shape != (input_matrix.shape[0], rows):
        raise ValueError(
            f"Expected output shape {(input_matrix.shape[0], rows)}, got {tuple(output_matrix.shape)}"
        )
    token_count = int(input_matrix.shape[0])
    if token_count < 1:
        raise ValueError("At least one token vector is required.")
    # Tile eight token vectors so each decoded quantized weight block is
    # reused across more rows. Five real Q3_K video/audio projections passed
    # parity and were faster than both tile-4 and the original batch kernel.
    if token_count >= 16:
        return _fused_kquant_tiled_linear(
            packed_weights, input_matrix, output_matrix, rows, columns,
            blocks_per_row, quant_kind, block_bytes, tile_tokens=8,
        )
    _LTX2_FUSED_KQUANT_BATCH_KERNEL[(rows, token_count)](
        packed_weights, input_matrix, output_matrix, columns, blocks_per_row,
        quant_kind, block_bytes, rows, columns, num_warps=8,
    )
    return output_matrix



def _fused_kquant_tiled_linear(packed_weights, input_matrix, output_matrix, rows, columns, blocks_per_row, quant_kind, block_bytes, tile_tokens=4):
    """Reuse one decoded 256-value weight block across a tile of token vectors."""
    if _LTX2_FUSED_KQUANT_TILED_KERNEL is None:
        raise RuntimeError("Triton tiled packed K-quant kernel is unavailable.")
    if input_matrix.ndim != 2 or output_matrix.ndim != 2:
        raise ValueError("Input and output must be two-dimensional token matrices.")
    token_count = int(input_matrix.shape[0])
    if token_count < 1 or input_matrix.shape[1] != columns:
        raise ValueError("Invalid tiled linear input shape.")
    if tuple(output_matrix.shape) != (token_count, rows):
        raise ValueError("Invalid tiled linear output shape.")
    if tile_tokens not in (1, 2, 4, 8):
        raise ValueError("tile_tokens must be 1, 2, 4, or 8.")
    grid = (rows, _triton.cdiv(token_count, tile_tokens))
    _LTX2_FUSED_KQUANT_TILED_KERNEL[grid](
        packed_weights, input_matrix, output_matrix, columns, blocks_per_row,
        quant_kind, block_bytes, rows, token_count, tile_tokens, num_warps=4,
    )
    return output_matrix



