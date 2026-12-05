"""Isolated LTX-2.3 AV sampler using V2-processed modality contexts.

This is a beta-only fork of the proven block-streaming sampler. LTX-2.3
conditioning arrives already projected and connector-processed at widths
4096 (video) + 2048 (audio); unlike V1, no caption projection is applied here.
"""
from __future__ import annotations
import gc
import logging
import time
import numpy as np
import torch
import torch.nn.functional as F
from .gemma_cache_quant_linear import LTX2DenseLinear, LTX2PackedKQuantLinear
from .standalone_runtime.runtime_model import LTX2NativeRuntime
VIDEO_DIM=4096
AUDIO_DIM=2048
VIDEO_CONTEXT_DIM=4096
AUDIO_CONTEXT_DIM=2048
# LTX-2.3 distilled GGUF config: timestep_scale_multiplier=1000 and
# av_ca_timestep_scale_multiplier=1000, so AV gate AdaLN sees sigma * 1000.
AV_CA_TIMESTEP_SCALE_MULTIPLIER=1000.0
HEADS=32
VIDEO_HEAD_DIM=128
AUDIO_HEAD_DIM=64
NORM_EPS=1e-5
ACTIVATION_NORM_EPS=1e-6
log=logging.getLogger(__name__)
GGML_TYPES={0:"F32",30:"BF16",11:"Q3_K",13:"Q5_K"}
DENSE_TYPES={0:("F32",np.dtype("<f4")),30:("BF16",np.dtype("<u2"))}
def _entry(reader,name):
    info=reader.tensor_info(name)
    kind={"F32":0,"BF16":30,"Q3_K":11,"Q5_K":13}.get(info.ggml_type)
    if kind is None: raise ValueError(f"{name}: unsupported GGUF type {info.ggml_type}")
    return name,info.shape,kind,0
def _dense_array(reader,name):
    _,dims,kind,_=_entry(reader,name)
    if kind not in DENSE_TYPES: raise ValueError(f"{name}: expected F32/BF16 dense parameter")
    raw=np.asarray(reader.tensor_data(name)).view(np.uint8).reshape(-1)
    values=np.frombuffer(raw,dtype=DENSE_TYPES[kind][1]).copy()
    tensor=torch.from_numpy(values)
    tensor=tensor.view(torch.bfloat16).float() if kind==30 else tensor.float()
    return tensor,tuple(int(d) for d in dims),GGML_TYPES[kind]

class GGUFBlockWeights:
    """One-block GGUF projection runner; matrix payloads are staged one at a time."""

    def __init__(self, reader, block_index):
        self.reader = reader
        self.block_index = int(block_index)
        self.prefix = f"transformer_blocks.{self.block_index}."
        self.entries = reader.tensor_map
        self.quant_counts = {}
        self.linear_count = 0
        self.ffn_shapes = {}
        # The GGUF schema is immutable for this handle. Validate each block once,
        # not on every denoising step.
        cache = getattr(reader, "_ltx2_beta_schema_cache", None)
        if cache is None:
            cache = {}
            reader._ltx2_beta_schema_cache = cache
        cached = cache.get(self.block_index)
        if cached is None:
            self._validate_block()
            cache[self.block_index] = (
                self.block_tensor_count, self.video_ff_hidden, self.audio_ff_hidden
            )
        else:
            self.block_tensor_count, self.video_ff_hidden, self.audio_ff_hidden = cached

    def _name(self, suffix):
        return self.prefix + suffix

    def _validate_linear(self, suffix, in_features, out_features):
        name = self._name(suffix)
        item = _entry(self.reader, name)
        _, dims, kind, _ = item
        if len(dims) != 2 or tuple(map(int, dims)) != (int(in_features), int(out_features)):
            raise ValueError(
                f"{name}: GGUF dimensions {list(dims)}; expected "
                f"[{in_features}, {out_features}] (input, output)"
            )
        if kind not in (0, 30, 11, 13):
            raise ValueError(f"{name}: unsupported B5 weight type {GGML_TYPES.get(kind, kind)}")
        bias_name = self._name(suffix[:-6] + "bias")
        _entry(self.reader, bias_name)
        return name, bias_name, kind

    def _validate_attention(self, module, query_dim, context_dim, heads, head_dim):
        inner = heads * head_dim
        self._validate_linear(f"{module}.to_q.weight", query_dim, inner)
        self._validate_linear(f"{module}.to_k.weight", context_dim, inner)
        self._validate_linear(f"{module}.to_v.weight", context_dim, inner)
        self._validate_linear(f"{module}.to_out.0.weight", inner, query_dim)
        self._validate_linear(f"{module}.to_gate_logits.weight", query_dim, heads)
        for norm in ("q_norm.weight", "k_norm.weight"):
            name = self._name(f"{module}.{norm}")
            _, dims, kind, _ = _entry(self.reader, name)
            if tuple(map(int, dims)) != (inner,) or kind not in DENSE_TYPES:
                raise ValueError(f"{name}: expected dense norm vector [{inner}], found {list(dims)} {GGML_TYPES.get(kind, kind)}")

    def _validate_ff(self, module, dim):
        first = self._name(f"{module}.net.0.proj.weight")
        second = self._name(f"{module}.net.2.weight")
        _, d1, k1, _ = _entry(self.reader, first)
        _, d2, k2, _ = _entry(self.reader, second)
        if len(d1) != 2 or int(d1[0]) != dim:
            raise ValueError(f"{first}: expected GGUF [input={dim}, hidden], got {list(d1)}")
        hidden = int(d1[1])
        self.ffn_shapes[module] = (tuple(map(int, d1)), tuple(map(int, d2)))
        if len(d2) != 2 or tuple(map(int, d2)) != (hidden, dim):
            raise ValueError(f"{second}: expected GGUF [{hidden}, {dim}], got {list(d2)}")
        for name, kind in ((first, k1), (second, k2)):
            if kind not in (0, 30, 11, 13):
                raise ValueError(f"{name}: unsupported B5 weight type {GGML_TYPES.get(kind, kind)}")
        for suffix, size in (("net.0.proj.bias", hidden), ("net.2.bias", dim)):
            name = self._name(f"{module}.{suffix}")
            _, dims, kind, _ = _entry(self.reader, name)
            if tuple(map(int, dims)) != (size,) or kind not in DENSE_TYPES:
                raise ValueError(f"{name}: expected dense bias [{size}], got {list(dims)} {GGML_TYPES.get(kind, kind)}")
        return hidden

    def _validate_table(self, name, rows, width):
        tensor_name = self._name(name)
        _, dims, kind, _ = _entry(self.reader, tensor_name)
        if tuple(map(int, dims)) != (width, rows) or kind not in DENSE_TYPES:
            raise ValueError(
                f"{tensor_name}: expected GGUF [{width}, {rows}] F32/BF16, "
                f"got {list(dims)} {GGML_TYPES.get(kind, kind)}"
            )

    def _validate_block(self):
        self.block_tensor_count = sum(
            name.startswith(self.prefix) for name in self.entries
        )
        if self.block_tensor_count != 86:
            raise ValueError(
                f"Block {self.block_index}: expected the LTX-2.3 cross-attention-AdaLN gated schema of 86 tensors, "
                f"found {self.block_tensor_count}"
            )
        attention = (
            ("attn1", VIDEO_DIM, VIDEO_DIM, HEADS, VIDEO_HEAD_DIM),
            ("attn2", VIDEO_DIM, VIDEO_DIM, HEADS, VIDEO_HEAD_DIM),
            ("audio_attn1", AUDIO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM),
            ("audio_attn2", AUDIO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM),
            ("audio_to_video_attn", VIDEO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM),
            ("video_to_audio_attn", AUDIO_DIM, VIDEO_DIM, HEADS, AUDIO_HEAD_DIM),
        )
        for spec in attention:
            self._validate_attention(*spec)
        self.video_ff_hidden = self._validate_ff("ff", VIDEO_DIM)
        self.audio_ff_hidden = self._validate_ff("audio_ff", AUDIO_DIM)
        self._validate_table("scale_shift_table", 9, VIDEO_DIM)
        self._validate_table("audio_scale_shift_table", 9, AUDIO_DIM)
        self._validate_table("scale_shift_table_a2v_ca_video", 5, VIDEO_DIM)
        self._validate_table("scale_shift_table_a2v_ca_audio", 5, AUDIO_DIM)
        self._validate_table("prompt_scale_shift_table", 2, VIDEO_DIM)
        self._validate_table("audio_prompt_scale_shift_table", 2, AUDIO_DIM)

    def linear(self, suffix, x, in_features, out_features):
        name, bias_name, kind = self._validate_linear(suffix, in_features, out_features)
        return self._linear_by_name(name, bias_name, kind, x, in_features, out_features)

    def global_linear(self, name, x, in_features, out_features):
        _, dims, kind, _ = _entry(self.reader, name)
        if len(dims) != 2 or tuple(map(int, dims)) != (int(in_features), int(out_features)):
            raise ValueError(f"{name}: expected GGUF [{in_features},{out_features}], got {list(dims)}")
        if kind not in (0, 30, 11, 13):
            raise ValueError(f"{name}: unsupported dense/quant type {GGML_TYPES.get(kind, kind)}")
        bias_name = name[:-6] + "bias"
        _entry(self.reader, bias_name)
        return self._linear_by_name(name, bias_name, kind, x, in_features, out_features)

    def _linear_by_name(self, name, bias_name, kind, x, in_features, out_features):
        if x.device.type != "cuda" or x.dtype != torch.float32:
            raise TypeError(f"{name}: input must be CUDA float32")
        if x.ndim < 2 or x.shape[-1] != in_features:
            raise ValueError(f"{name}: expected [...,{in_features}] input, got {tuple(x.shape)}")
        leading_shape = tuple(x.shape[:-1])
        flat = x.reshape(-1, in_features).contiguous()
        if kind in (11, 13):
            layer = LTX2PackedKQuantLinear.from_handle(self.reader, name, device="cuda")
            bias_values, bias_dims, _ = _dense_array(self.reader, bias_name)
            if tuple(bias_dims) != (out_features,):
                raise ValueError(f"{bias_name}: expected [{out_features}], got {list(bias_dims)}")
            result = layer(flat, bias_values.to(device="cuda", dtype=torch.float32))
            quant_name = GGML_TYPES[kind]
        else:
            layer = LTX2DenseLinear.from_handle(
                self.reader, name, bias_name=bias_name, device="cuda"
            )
            result = layer(flat).float()
            quant_name = GGML_TYPES[kind]
        self.quant_counts[quant_name] = self.quant_counts.get(quant_name, 0) + 1
        self.linear_count += 1
        del layer, flat
        return result.reshape(*leading_shape, out_features)

    def vector(self, suffix, width):
        name = self._name(suffix)
        values, dims, _ = _dense_array(self.reader, name)
        if dims != (width,):
            raise ValueError(f"{name}: expected vector [{width}], got {list(dims)}")
        return values.to(device="cuda", dtype=torch.float32)

    def table(self, suffix, rows, width):
        name = self._name(suffix)
        values, dims, _ = _dense_array(self.reader, name)
        if dims != (width, rows):
            raise ValueError(f"{name}: expected GGUF table [{width},{rows}], got {list(dims)}")
        return values.reshape(rows, width).to(device="cuda", dtype=torch.float32)

    def rms_norm(self, x, suffix, eps):
        weight = self.vector(suffix, x.shape[-1])
        result = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        result = result * weight
        del weight
        return result

    def attention(
        self, module, x, context, query_dim, context_dim, heads, head_dim,
        q_pe=None, k_pe=None, mask=None,
    ):
        inner = heads * head_dim
        q = self.linear(f"{module}.to_q.weight", x, query_dim, inner)
        k = self.linear(f"{module}.to_k.weight", context, context_dim, inner)
        v = self.linear(f"{module}.to_v.weight", context, context_dim, inner)
        q = self.rms_norm(q, f"{module}.q_norm.weight", NORM_EPS)
        k = self.rms_norm(k, f"{module}.k_norm.weight", NORM_EPS)

        if q_pe is not None:
            from .standalone_runtime.rope import apply_rotary_emb
            q = apply_rotary_emb(q, q_pe)
        if k_pe is not None:
            from .standalone_runtime.rope import apply_rotary_emb
            k = apply_rotary_emb(k, k_pe)
        elif q_pe is not None:
            from .standalone_runtime.rope import apply_rotary_emb
            k = apply_rotary_emb(k, q_pe)

        batch, q_tokens, _ = q.shape
        k_tokens = k.shape[1]
        q = q.reshape(batch, q_tokens, heads, head_dim).transpose(1, 2).contiguous()
        k = k.reshape(batch, k_tokens, heads, head_dim).transpose(1, 2).contiguous()
        v = v.reshape(batch, k_tokens, heads, head_dim).transpose(1, 2).contiguous()
        attended = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).contiguous()
        # LTX-2.3 enables per-head attention gates on all six AV attention
        # modules. Match ComfyUI CrossAttention: gate the attended heads before
        # the output projection, using the original query input.
        gate_logits = self.linear(
            f"{module}.to_gate_logits.weight", x, query_dim, heads
        )
        attended = attended.view(batch, q_tokens, heads, head_dim)
        attended = attended * (2.0 * torch.sigmoid(gate_logits)).unsqueeze(-1)
        attended = attended.reshape(batch, q_tokens, inner)
        result = self.linear(f"{module}.to_out.0.weight", attended, inner, query_dim)
        del q, k, v, attended
        return result

    def ada(self, table, timestep, start, stop):
        return (table[start:stop].view(1, 1, stop - start, -1) + timestep[:, :, start:stop, :]).unbind(dim=2)

    @staticmethod
    def _trace_rms(trace, name, tensor):
        if trace is not None:
            trace[name] = tensor.float().square().mean().sqrt().item()

    def feed_forward(self, module, x, dim, hidden, trace=None, reference_capture=None):
        self._trace_rms(trace, f"{module}_input", x)
        if reference_capture is not None:
            reference_capture["input"] = x.detach().cpu().numpy().copy()
        projected = self.linear(f"{module}.net.0.proj.weight", x, dim, hidden)
        self._trace_rms(trace, f"{module}_project", projected)
        if reference_capture is not None:
            reference_capture["project_cuda"] = projected.detach().cpu().numpy().copy()
        activated = F.gelu(projected, approximate="tanh")
        self._trace_rms(trace, f"{module}_gelu", activated)
        if reference_capture is not None:
            reference_capture["gelu_cuda"] = activated.detach().cpu().numpy().copy()
        result = self.linear(f"{module}.net.2.weight", activated, hidden, dim)
        self._trace_rms(trace, f"{module}_output", result)
        if reference_capture is not None:
            reference_capture["output_cuda"] = result.detach().cpu().numpy().copy()
        del projected, activated
        return result

    def forward(self, video, audio, video_context, audio_context, attention_mask,
                video_pe, audio_pe, video_cross_pe, audio_cross_pe, modulation=None,
                stage_trace=None, ffn_reference_capture=None,
                video_ffn_reference_capture=None):
        batch, video_tokens, _ = video.shape
        audio_tokens = audio.shape[1]
        v_table = self.table("scale_shift_table", 9, VIDEO_DIM)
        a_table = self.table("audio_scale_shift_table", 9, AUDIO_DIM)
        v_prompt_table = self.table("prompt_scale_shift_table", 2, VIDEO_DIM)
        a_prompt_table = self.table("audio_prompt_scale_shift_table", 2, AUDIO_DIM)
        a2v_audio_table = self.table("scale_shift_table_a2v_ca_audio", 5, AUDIO_DIM)
        a2v_video_table = self.table("scale_shift_table_a2v_ca_video", 5, VIDEO_DIM)

        # B5.0 keeps zero modulation; B5.1 supplies checkpoint AdaLN outputs.
        if modulation is None:
            v_ts = torch.zeros((batch, video_tokens, 9, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_ts = torch.zeros((batch, audio_tokens, 9, AUDIO_DIM), device="cuda", dtype=torch.float32)
            v_cross_ss_ts = torch.zeros((batch, video_tokens, 4, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_cross_ss_ts = torch.zeros((batch, audio_tokens, 4, AUDIO_DIM), device="cuda", dtype=torch.float32)
            v_cross_gate_ts = torch.zeros((batch, video_tokens, 1, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_cross_gate_ts = torch.zeros((batch, audio_tokens, 1, AUDIO_DIM), device="cuda", dtype=torch.float32)
            v_prompt_ts = torch.zeros((batch, 1, 2, VIDEO_DIM), device="cuda", dtype=torch.float32)
            a_prompt_ts = torch.zeros((batch, 1, 2, AUDIO_DIM), device="cuda", dtype=torch.float32)
        else:
            v_ts, a_ts = modulation["video_timestep"], modulation["audio_timestep"]
            if ffn_reference_capture is not None:
                ffn_reference_capture["audio_timestep_modulation"] = a_ts.detach().cpu().numpy().copy()
                ffn_reference_capture["audio_scale_shift_table"] = a_table.detach().cpu().numpy().copy()
            if video_ffn_reference_capture is not None:
                video_ffn_reference_capture["video_timestep_modulation"] = v_ts.detach().cpu().numpy().copy()
                video_ffn_reference_capture["video_scale_shift_table"] = v_table.detach().cpu().numpy().copy()
            v_cross_ss_ts = modulation["video_cross_scale_shift"]
            a_cross_ss_ts = modulation["audio_cross_scale_shift"]
            v_cross_gate_ts, a_cross_gate_ts = modulation["video_cross_gate"], modulation["audio_cross_gate"]
            v_prompt_ts = modulation["video_prompt_timestep"]
            a_prompt_ts = modulation["audio_prompt_timestep"]
            required = (
                (v_ts, (batch, video_tokens, 9, VIDEO_DIM)),
                (a_ts, (batch, audio_tokens, 9, AUDIO_DIM)),
                (v_cross_ss_ts, (batch, video_tokens, 4, VIDEO_DIM)),
                (a_cross_ss_ts, (batch, audio_tokens, 4, AUDIO_DIM)),
                (v_cross_gate_ts, (batch, video_tokens, 1, VIDEO_DIM)),
                (a_cross_gate_ts, (batch, audio_tokens, 1, AUDIO_DIM)),
                (v_prompt_ts, (batch, 1, 2, VIDEO_DIM)),
                (a_prompt_ts, (batch, 1, 2, AUDIO_DIM)),
            )
            for tensor, shape in required:
                valid_shape = (
                    tensor.shape[0] == shape[0]
                    and tensor.shape[1] in (1, shape[1])
                    and tuple(tensor.shape[2:]) == tuple(shape[2:])
                )
                if not valid_shape or tensor.device.type != "cuda":
                    raise ValueError(f"Bad B5.1 modulation tensor: expected CUDA [B,1|{shape[1]},{shape[2]},{shape[3]}], got {tuple(tensor.shape)} on {tensor.device}")

        # Video self-attention and text cross-attention.
        v_shift, v_scale = self.ada(v_table, v_ts, 0, 2)
        v_gate = self.ada(v_table, v_ts, 2, 3)[0]
        v_input = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        v_input = v_input * (1 + v_scale) + v_shift
        v_attn = self.attention(
            "attn1", v_input, v_input, VIDEO_DIM, VIDEO_DIM, HEADS, VIDEO_HEAD_DIM,
            q_pe=video_pe, k_pe=video_pe,
        )
        video = video + v_attn * v_gate
        v_text_input = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        v_q_shift, v_q_scale, v_q_gate = self.ada(v_table, v_ts, 6, 9)
        v_text_input = v_text_input * (1.0 + v_q_scale) + v_q_shift
        v_prompt_mod = v_prompt_table.view(1, 1, 2, VIDEO_DIM) + (
            modulation["video_prompt_timestep"] if modulation is not None else v_prompt_ts
        )
        v_kv_shift, v_kv_scale = v_prompt_mod.unbind(dim=2)
        v_text_context = video_context * (1.0 + v_kv_scale) + v_kv_shift
        v_text = self.attention(
            "attn2", v_text_input, v_text_context, VIDEO_DIM, VIDEO_DIM,
            HEADS, VIDEO_HEAD_DIM, mask=attention_mask,
        )
        video = video + v_text * v_q_gate
        del v_shift, v_scale, v_gate, v_input, v_attn, v_text_input, v_text
        del v_q_shift, v_q_scale, v_q_gate, v_kv_shift, v_kv_scale, v_prompt_mod, v_text_context

        # Audio self-attention and text cross-attention.
        a_shift, a_scale = self.ada(a_table, a_ts, 0, 2)
        a_gate = self.ada(a_table, a_ts, 2, 3)[0]
        a_input = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_input = a_input * (1 + a_scale) + a_shift
        a_attn = self.attention(
            "audio_attn1", a_input, a_input, AUDIO_DIM, AUDIO_DIM,
            HEADS, AUDIO_HEAD_DIM, q_pe=audio_pe, k_pe=audio_pe,
        )
        audio = audio + a_attn * a_gate
        if stage_trace is not None:
            stage_trace["audio_self"] = audio.float().square().mean().sqrt().item()
        a_text_input = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_q_shift, a_q_scale, a_q_gate = self.ada(a_table, a_ts, 6, 9)
        a_text_input = a_text_input * (1.0 + a_q_scale) + a_q_shift
        a_prompt_mod = a_prompt_table.view(1, 1, 2, AUDIO_DIM) + (
            modulation["audio_prompt_timestep"] if modulation is not None else a_prompt_ts
        )
        a_kv_shift, a_kv_scale = a_prompt_mod.unbind(dim=2)
        a_text_context = audio_context * (1.0 + a_kv_scale) + a_kv_shift
        a_text = self.attention(
            "audio_attn2", a_text_input, a_text_context, AUDIO_DIM, AUDIO_DIM,
            HEADS, AUDIO_HEAD_DIM, mask=attention_mask,
        )
        audio = audio + a_text * a_q_gate
        if stage_trace is not None:
            stage_trace["audio_text"] = audio.float().square().mean().sqrt().item()
        del a_shift, a_scale, a_gate, a_input, a_attn, a_text_input, a_text
        del a_q_shift, a_q_scale, a_q_gate, a_kv_shift, a_kv_scale, a_prompt_mod, a_text_context

        # Bidirectional AV exchange uses snapshots taken before either direction.
        video_pre_av = video
        audio_pre_av = audio
        v_norm3 = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_norm3 = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)

        a2v_a = self.ada(a2v_audio_table, a_cross_ss_ts, 0, 4)
        a2v_v = self.ada(a2v_video_table, v_cross_ss_ts, 0, 4)
        a2v_v_scaled = v_norm3 * (1 + a2v_v[0]) + a2v_v[1]
        a2v_a_scaled = a_norm3 * (1 + a2v_a[0]) + a2v_a[1]
        a2v = self.attention(
            "audio_to_video_attn", a2v_v_scaled, a2v_a_scaled,
            VIDEO_DIM, AUDIO_DIM, HEADS, AUDIO_HEAD_DIM,
            q_pe=video_cross_pe, k_pe=audio_cross_pe,
        )
        a2v_gate = (
            a2v_video_table[4].view(1, 1, 1, VIDEO_DIM)
            + v_cross_gate_ts
        ).squeeze(2)
        video = video + a2v * a2v_gate

        v2a_a_scaled = a_norm3 * (1 + a2v_a[2]) + a2v_a[3]
        v2a_v_scaled = v_norm3 * (1 + a2v_v[2]) + a2v_v[3]
        v2a = self.attention(
            "video_to_audio_attn", v2a_a_scaled, v2a_v_scaled,
            AUDIO_DIM, VIDEO_DIM, HEADS, AUDIO_HEAD_DIM,
            q_pe=audio_cross_pe, k_pe=video_cross_pe,
        )
        v2a_gate = (
            a2v_audio_table[4].view(1, 1, 1, AUDIO_DIM)
            + a_cross_gate_ts
        ).squeeze(2)
        audio = audio + v2a * v2a_gate
        if stage_trace is not None:
            stage_trace["audio_v2a"] = audio.float().square().mean().sqrt().item()
        del video_pre_av, audio_pre_av, v_norm3, a_norm3, a2v_a_scaled, a2v_v_scaled
        del v2a_a_scaled, v2a_v_scaled, a2v, a2v_gate, v2a, v2a_gate

        # Video/audio gated feed-forward networks.
        v_shift, v_scale = self.ada(v_table, v_ts, 3, 5)
        v_ff_input = video * torch.rsqrt(video.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        v_ff_input = v_ff_input * (1 + v_scale) + v_shift
        trace_video_ffn = stage_trace if stage_trace is not None and stage_trace.get("trace_video_ffn") else None
        if trace_video_ffn is not None:
            self._trace_rms(trace_video_ffn, "video_ffn_residual_in", video)
            self._trace_rms(trace_video_ffn, "video_ffn_norm_adaln", v_ff_input)
        if video_ffn_reference_capture is not None:
            video_ffn_reference_capture["residual_in"] = video.detach().cpu().numpy().copy()
        v_ff = self.feed_forward(
            "ff", v_ff_input, VIDEO_DIM, self.video_ff_hidden,
            trace_video_ffn, video_ffn_reference_capture,
        )
        v_ff_gate = self.ada(v_table, v_ts, 5, 6)[0]
        if video_ffn_reference_capture is not None:
            video_ffn_reference_capture["gate"] = v_ff_gate.detach().cpu().numpy().copy()
            video_ffn_reference_capture["gated_update_cuda"] = (v_ff * v_ff_gate).detach().cpu().numpy().copy()
        if trace_video_ffn is not None:
            self._trace_rms(trace_video_ffn, "video_ffn_gate", v_ff_gate)
            self._trace_rms(trace_video_ffn, "video_ffn_gated_update", v_ff * v_ff_gate)
        video = video + v_ff * v_ff_gate
        if video_ffn_reference_capture is not None:
            video_ffn_reference_capture["residual_out_cuda"] = video.detach().cpu().numpy().copy()
        if trace_video_ffn is not None:
            self._trace_rms(trace_video_ffn, "video_ffn_residual_out", video)

        a_shift, a_scale = self.ada(a_table, a_ts, 3, 5)
        a_ff_input = audio * torch.rsqrt(audio.square().mean(dim=-1, keepdim=True) + ACTIVATION_NORM_EPS)
        a_ff_input = a_ff_input * (1 + a_scale) + a_shift
        self._trace_rms(stage_trace, "audio_ffn_residual_in", audio)
        self._trace_rms(stage_trace, "audio_ffn_norm_adaln", a_ff_input)
        if ffn_reference_capture is not None:
            ffn_reference_capture["residual_in"] = audio.detach().cpu().numpy().copy()
        a_ff = self.feed_forward(
            "audio_ff", a_ff_input, AUDIO_DIM, self.audio_ff_hidden,
            stage_trace, ffn_reference_capture,
        )
        a_ff_gate = self.ada(a_table, a_ts, 5, 6)[0]
        if ffn_reference_capture is not None:
            ffn_reference_capture["audio_ffn_gate_actual"] = a_ff_gate.detach().cpu().numpy().copy()
        self._trace_rms(stage_trace, "audio_ffn_gate", a_ff_gate)
        self._trace_rms(stage_trace, "audio_ffn_gated_update", a_ff * a_ff_gate)
        if ffn_reference_capture is not None:
            ffn_reference_capture["gate"] = a_ff_gate.detach().cpu().numpy().copy()
            ffn_reference_capture["gated_update_cuda"] = (a_ff * a_ff_gate).detach().cpu().numpy().copy()
        audio = audio + a_ff * a_ff_gate
        if ffn_reference_capture is not None:
            ffn_reference_capture["residual_out_cuda"] = audio.detach().cpu().numpy().copy()
        self._trace_rms(stage_trace, "audio_ffn_residual_out", audio)
        if stage_trace is not None:
            stage_trace["audio_ffn"] = audio.float().square().mean().sqrt().item()

        del v_table, a_table, v_prompt_table, a_prompt_table, a2v_audio_table, a2v_video_table
        del v_ts, a_ts, v_cross_ss_ts, a_cross_ss_ts, v_cross_gate_ts, a_cross_gate_ts
        del v_prompt_ts, a_prompt_ts
        del v_shift, v_scale, v_ff_input, v_ff, v_ff_gate
        del a_shift, a_scale, a_ff_input, a_ff, a_ff_gate
        return video, audio



def _rope(coords, dim, heads, max_pos):
    # Match ComfyUI's LTXBaseModel._precompute_freqs_cis implementation.
    from .standalone_runtime.rope import (
        generate_freq_grid_np,
        generate_freqs,
        freqs_cis_matrix,
    )
    coords = coords.to(device="cpu", dtype=torch.float32)
    indices = generate_freq_grid_np(10000.0, coords.shape[1], dim)
    # LTX-2.3 transformer config sets use_middle_indices_grid=true.
    # Each latent token is positioned at the midpoint of its pixel/latent cell.
    # Using the cell start instead changes every RoPE phase and breaks denoising.
    freqs = generate_freqs(indices, coords, max_pos, True)
    pad_size = dim // 2 - freqs.shape[-1]
    if pad_size < 0:
        raise ValueError(
            f"RoPE frequency width {freqs.shape[-1]} exceeds target {dim // 2}"
        )
    return freqs_cis_matrix(
        freqs,
        pad_size,
        True,
        heads,
        torch.float32,
    )[0].to(device="cuda"), True



def _adaln(weights, prefix, t, width, count, multiplier=1000.0):
    from .standalone_runtime.primitives import get_timestep_embedding
    b = t.shape[0]
    t = t.reshape(b, -1) * multiplier
    emb = get_timestep_embedding(t.flatten(), 256, flip_sin_to_cos=True,
                                 downscale_freq_shift=0.0, scale=1.0).to("cuda", torch.float32)
    h = weights.global_linear(f"{prefix}.emb.timestep_embedder.linear_1.weight", emb, 256, width)
    h = F.silu(h)
    h = weights.global_linear(f"{prefix}.emb.timestep_embedder.linear_2.weight", h, width, width)
    h = F.silu(h)
    y = weights.global_linear(f"{prefix}.linear.weight", h, width, count * width)
    del emb, h
    return y.reshape(b, -1, count, width)


def _expand(x, n):
    # Keep scalar/per-sample timesteps compressed. The block's AdaLN additions
    # broadcast across tokens, matching ComfyUI CompressedTimestep behaviour.
    if x.shape[1] not in (1, n):
        raise ValueError(f"AdaLN timestep count {x.shape[1]} cannot cover {n} tokens")
    return x.contiguous()


def _make_modulation(w, b, nv, na, t, video_timestep_values=None):
    if video_timestep_values is None:
        tv = torch.full((b, 1), float(t), device="cuda", dtype=torch.float32)
    else:
        tv = video_timestep_values.to(device="cuda", dtype=torch.float32).reshape(b, -1)
        if tv.shape[1] != nv:
            raise ValueError(f"Video timestep mask has {tv.shape[1]} tokens; expected {nv}")
    ta = torch.full((b, 1), float(t), device="cuda", dtype=torch.float32)
    video_gate_t = ta
    audio_gate_t = tv.max(dim=1, keepdim=True).values
    m = {
        "video_timestep": _adaln(w, "adaln_single", tv, VIDEO_DIM, 9),
        "audio_timestep": _adaln(w, "audio_adaln_single", ta, AUDIO_DIM, 9),
        "video_cross_scale_shift": _adaln(w, "av_ca_video_scale_shift_adaln_single", tv, VIDEO_DIM, 4),
        "audio_cross_scale_shift": _adaln(w, "av_ca_audio_scale_shift_adaln_single", ta, AUDIO_DIM, 4),
        "video_cross_gate": _adaln(
            w, "av_ca_a2v_gate_adaln_single", video_gate_t, VIDEO_DIM, 1,
            AV_CA_TIMESTEP_SCALE_MULTIPLIER,
        ),
        "audio_cross_gate": _adaln(
            w, "av_ca_v2a_gate_adaln_single", audio_gate_t, AUDIO_DIM, 1,
            AV_CA_TIMESTEP_SCALE_MULTIPLIER,
        ),
        # LTX-2.3 has_prompt_adaln=true: prompt-side K/V scale and shift are
        # timestep-conditioned, not just the static per-block table.
        "video_prompt_timestep": _adaln(
            w, "prompt_adaln_single", tv.max(dim=1, keepdim=True).values,
            VIDEO_DIM, 2,
        ),
        "audio_prompt_timestep": _adaln(
            w, "audio_prompt_adaln_single", ta.max(dim=1, keepdim=True).values,
            AUDIO_DIM, 2,
        ),
    }
    for key, n in (("video_timestep",nv),("video_cross_scale_shift",nv),("video_cross_gate",nv),
                   ("audio_timestep",na),("audio_cross_scale_shift",na),("audio_cross_gate",na)):
        m[key] = _expand(m[key], n)
    return m





def _patchify(video_latent,audio_latent,causal=False):
    from .standalone_runtime.primitives import AudioPatchifier, SymmetricPatchifier, latent_to_pixel_coords
    vp=SymmetricPatchifier(1,start_end=True); vt,vc=vp.patchify(video_latent)
    vc=latent_to_pixel_coords(vc,(8,32,32),causal_fix=bool(causal))
    ap=AudioPatchifier(1,start_end=True); at,ac=ap.patchify(audio_latent)
    return vt,at,vc,ac

def _final_stream(weights,hidden,prefix,table_name,projection_name,width,timestep):
    from .standalone_runtime.primitives import get_timestep_embedding
    ts=torch.full((hidden.shape[0],1),float(timestep)*1000.0,device="cuda",dtype=torch.float32)
    emb=get_timestep_embedding(ts.reshape(-1),256,flip_sin_to_cos=True,downscale_freq_shift=0.0,scale=1.0).to(device="cuda",dtype=torch.float32)
    h=weights.global_linear(f"{prefix}.emb.timestep_embedder.linear_1.weight",emb,256,width)
    h=F.silu(h)
    h=weights.global_linear(f"{prefix}.emb.timestep_embedder.linear_2.weight",h,width,width)
    table_values,dims,_=_dense_array(weights.reader,table_name)
    if dims!=(width,2): raise ValueError(f"{table_name}: expected [{width},2], got {dims}")
    table=table_values.reshape(2,width).to(device="cuda",dtype=torch.float32)
    h=h.reshape(hidden.shape[0],-1,width)
    shift=table[0].view(1,1,width)+h
    scale=table[1].view(1,1,width)+h
    norm=F.layer_norm(hidden,(width,),eps=1e-6)
    return weights.global_linear(projection_name,norm*(1.0+scale)+shift,width,128)



class ReusableBlockStagingPool:
    """Fixed per-projection CUDA storage reused as each transformer block is streamed."""

    def __init__(self):
        self._slots = {}
        self.allocations = 0
        self.reuses = 0
        self.reserved_bytes = 0

    def _slot(self, key, shape, dtype):
        shape = tuple(int(x) for x in shape)
        slot = self._slots.get(key)
        if slot is None:
            tensor = torch.empty(shape, device="cuda", dtype=dtype)
            self._slots[key] = (tensor, shape, dtype)
            self.allocations += 1
            self.reserved_bytes += tensor.numel() * tensor.element_size()
            return tensor
        tensor, old_shape, old_dtype = slot
        if old_dtype != dtype:
            raise RuntimeError(
                f"Reusable staging slot {key}: dtype changed from {old_dtype} to {dtype}"
            )
        if dtype == torch.uint8 and len(shape) == 1 and len(old_shape) == 1:
            if shape[0] > tensor.numel():
                grown = torch.empty(shape, device="cuda", dtype=dtype)
                self._slots[key] = (grown, shape, dtype)
                self.allocations += 1
                self.reserved_bytes += grown.numel() * grown.element_size()
                return grown
            self.reuses += 1
            return tensor[:shape[0]]
        if old_shape != shape:
            raise RuntimeError(
                f"Reusable staging slot {key}: layout changed from "
                f"{old_shape} to {shape}"
            )
        self.reuses += 1
        return tensor

    @staticmethod
    def _mapped_host_values(reader, name):
        import warnings
        info = reader.tensor_info(name)
        kind = {"F32": 0, "BF16": 30}.get(info.ggml_type)
        if kind is None:
            raise ValueError(f"{name}: expected F32/BF16 staging source, got {info.ggml_type}")
        mapped = np.asarray(reader.tensor_data(name))
        if not mapped.flags.c_contiguous:
            raise RuntimeError(f"{name}: mmap tensor storage is not C-contiguous")
        raw = mapped.view(np.uint8).reshape(-1)
        if raw.nbytes != info.nbytes:
            raise RuntimeError(f"{name}: mmap byte view size mismatch")
        values = np.frombuffer(raw, dtype=DENSE_TYPES[kind][1])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            host = torch.from_numpy(values)
        if kind == 30:
            host = host.view(torch.bfloat16)
        return info, host

    def dense(self, reader, name, shape, dtype=torch.float32):
        info, host = self._mapped_host_values(reader, name)
        target = self._slot(".".join(name.split(".")[2:]), shape, dtype)
        source = host.reshape(tuple(shape))
        target.copy_(source)
        return target, target.numel() * target.element_size()

    def quantized(self, reader, name):
        import warnings
        info = reader.tensor_info(name)
        mapped = np.asarray(reader.tensor_data(name))
        if not mapped.flags.c_contiguous:
            raise RuntimeError(f"{name}: mmap tensor storage is not C-contiguous")
        raw = mapped.view(np.uint8).reshape(-1)
        if raw.nbytes != info.nbytes:
            raise RuntimeError(f"{name}: mmap byte view size mismatch")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            host = torch.from_numpy(raw)
        key = ".".join(name.split(".")[2:])
        target = self._slot(key, (info.nbytes,), torch.uint8)
        target.copy_(host)
        return target, info.nbytes

    def release(self):
        self._slots.clear()


class BlockSwapGGUFBlockWeights(GGUFBlockWeights):
    """Beta-identical block math backed by reusable, fixed CUDA staging slots."""

    def __init__(self, reader, block_index, staging_pool):
        super().__init__(reader, block_index)
        self.staging_pool = staging_pool
        self._staged_linears = {}
        self._staged_vectors = {}
        self._staged_tables = {}
        self._staged_bytes = 0
        table_names = {
            "scale_shift_table",
            "audio_scale_shift_table",
            "scale_shift_table_a2v_ca_video",
            "scale_shift_table_a2v_ca_audio",
            "prompt_scale_shift_table",
            "audio_prompt_scale_shift_table",
        }
        for name in self.entries:
            if not name.startswith(self.prefix) or not name.endswith(".weight"):
                continue
            info = self.reader.tensor_info(name)
            if len(info.shape) != 2 or name.rsplit(".", 1)[-2] in table_names:
                continue
            bias_name = name[:-6] + "bias"
            in_features, out_features = map(int, info.shape)
            if info.ggml_type in ("Q3_K", "Q5_K"):
                packed, weight_bytes = staging_pool.quantized(self.reader, name)
                layer = LTX2PackedKQuantLinear(
                    packed, in_features, out_features, info.ggml_type, name
                )
                bias, bias_bytes = staging_pool.dense(
                    self.reader, bias_name, (out_features,), torch.float32
                )
            elif info.ggml_type in ("F32", "BF16"):
                target_dtype = torch.float32 if info.ggml_type == "F32" else torch.float16
                weight, weight_bytes = staging_pool.dense(
                    self.reader, name, (out_features, in_features), target_dtype
                )
                bias, bias_bytes = staging_pool.dense(
                    self.reader, bias_name, (out_features,), target_dtype
                )
                layer = LTX2DenseLinear(
                    weight, name, in_features, out_features,
                    info.ggml_type, bias=bias
                )
            else:
                raise ValueError(f"{name}: unsupported block weight type {info.ggml_type}")
            self._staged_bytes += weight_bytes + bias_bytes
            self._staged_linears[name] = (layer, bias if info.ggml_type in ("Q3_K", "Q5_K") else None)

        for name in self.entries:
            if not name.startswith(self.prefix) or not name.endswith(".weight"):
                continue
            info = self.reader.tensor_info(name)
            suffix = name.rsplit(".", 1)[-2]
            if len(info.shape) == 1:
                width = int(info.shape[0])
                staged, nbytes = staging_pool.dense(
                    self.reader, name, (width,), torch.float32
                )
                self._staged_vectors[name] = staged
                self._staged_bytes += nbytes
            elif len(info.shape) == 2 and suffix in table_names:
                width, rows = map(int, info.shape)
                staged, nbytes = staging_pool.dense(
                    self.reader, name, (rows, width), torch.float32
                )
                self._staged_tables[name] = staged
                self._staged_bytes += nbytes

        for table_name in table_names:
            name = self.prefix + table_name
            info = self.reader.tensor_info(name)
            width, rows = map(int, info.shape)
            staged, nbytes = staging_pool.dense(
                self.reader, name, (rows, width), torch.float32
            )
            self._staged_tables[name] = staged
            self._staged_bytes += nbytes

        expected_linears = 34
        if len(self._staged_linears) != expected_linears:
            self.release()
            raise RuntimeError(
                f"Block {self.block_index}: staged {len(self._staged_linears)} linear weights; "
                f"expected {expected_linears}"
            )
        if len(self._staged_vectors) != 12 or len(self._staged_tables) != 6:
            self.release()
            raise RuntimeError(
                f"Block {self.block_index}: staged {len(self._staged_vectors)} vectors/"
                f"{len(self._staged_tables)} tables; expected 12/6"
            )

    @property
    def staged_bytes(self):
        return self._staged_bytes

    def _linear_by_name(self, name, bias_name, kind, x, in_features, out_features):
        if x.device.type != "cuda" or x.dtype != torch.float32:
            raise TypeError(f"{name}: input must be CUDA float32")
        try:
            layer, bias = self._staged_linears[name]
        except KeyError as exc:
            raise RuntimeError(f"{name}: weight is not staged in the active block") from exc
        if kind in (11, 13):
            result = layer(x.reshape(-1, in_features).contiguous(), bias=bias)
        else:
            result = layer(x.reshape(-1, in_features).contiguous()).float()
        return result.reshape(*x.shape[:-1], out_features)

    def vector(self, suffix, width):
        name = self._name(suffix)
        value = self._staged_vectors.get(name)
        if value is None or tuple(value.shape) != (width,):
            raise RuntimeError(f"{name}: staged vector missing or has wrong shape")
        return value

    def table(self, suffix, rows, width):
        name = self._name(suffix)
        value = self._staged_tables.get(name)
        if value is None or tuple(value.shape) != (rows, width):
            raise RuntimeError(f"{name}: staged table missing or has wrong shape")
        return value

    def release(self):
        self._staged_linears.clear()
        self._staged_vectors.clear()
        self._staged_tables.clear()
        self._staged_bytes = 0


def _make_noise(video_template,audio_template,seed):
    def valid(latent,label,rank,channels):
        if not isinstance(latent,dict) or "samples" not in latent: raise TypeError(f"{label} must be a LATENT dictionary")
        x=latent["samples"]
        if not isinstance(x,torch.Tensor) or x.ndim!=rank or x.shape[1]!=channels: raise ValueError(f"{label}.samples rank/channel mismatch")
        if not torch.isfinite(x).all(): raise ValueError(f"{label}.samples contains NaN/Inf")
        if latent.get("batch_index") is not None: raise ValueError(f"{label}: batch_index unsupported")
        return x
    v=valid(video_template,"video_latent",5,128); a=valid(audio_template,"audio_latent",4,8)
    if a.shape[0]!=v.shape[0] or a.shape[-1]!=16: raise ValueError("Audio latent must be [B,8,T,16] with matching batch")
    g=torch.Generator(device="cuda"); g.manual_seed(int(seed))
    vn=torch.randn(tuple(v.shape),generator=g,device="cuda",dtype=torch.float32).to(v.dtype)
    an=torch.randn(tuple(a.shape),generator=g,device="cuda",dtype=torch.float32).to(a.dtype)
    return {**video_template,"samples":vn},{**audio_template,"samples":an}


def _prepare_video_mask(video_template, samples):
    raw_mask = video_template.get("noise_mask")
    if raw_mask is None:
        return None
    if not isinstance(raw_mask, torch.Tensor):
        raise TypeError("video_latent.noise_mask must be a tensor")
    from .standalone_runtime.primitives import reshape_mask
    mask = reshape_mask(raw_mask, samples.shape).to(device="cuda", dtype=torch.float32)
    try:
        broadcast_shape = torch.broadcast_shapes(tuple(mask.shape), tuple(samples.shape))
        if tuple(broadcast_shape) != tuple(samples.shape):
            raise RuntimeError("mask broadcast does not match latent shape")
    except RuntimeError as exc:
        raise ValueError(
            f"video_latent.noise_mask shape {tuple(raw_mask.shape)} cannot cover "
            f"video samples {tuple(samples.shape)}"
        ) from exc
    if not torch.isfinite(mask).all():
        raise ValueError("video_latent.noise_mask contains NaN/Inf")
    if bool((mask < 0).any()) or bool((mask > 1).any()):
        raise ValueError("video_latent.noise_mask values must be in [0,1]")
    return mask

DISTILLED_SIGMAS = (
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
)


def distilled_step_count() -> int:
    """Return the number of intervals defined by the distilled-1.1 schedule."""
    return len(DISTILLED_SIGMAS) - 1


def _sigma_schedule(steps=None):
    """Build a requested number of intervals across the checkpoint's sigma curve."""
    if steps is None:
        return DISTILLED_SIGMAS
    steps = int(steps)
    if steps < 1:
        raise ValueError("Sampling steps must be a positive integer.")
    if steps == len(DISTILLED_SIGMAS) - 1:
        return DISTILLED_SIGMAS
    # Preserve both checkpoint endpoints and its non-linear curve while allowing
    # the user to choose the number of denoising intervals in Studio.
    positions = np.linspace(0.0, len(DISTILLED_SIGMAS) - 1, steps + 1)
    return tuple(float(v) for v in np.interp(
        positions, np.arange(len(DISTILLED_SIGMAS), dtype=np.float64),
        np.asarray(DISTILLED_SIGMAS, dtype=np.float64),
    ))

class LTX2GenerationCancelled(Exception):
    """Raised when a Studio generation is cooperatively interrupted."""


def _validate_global_adaln(handle, prefix, width, coefficient):
    """Validate one global timestep AdaLN MLP from the GGUF header."""
    # The sampler uses LTX2GGUFHandle, which exposes tensor_info/tensor_data;
    # its underlying gguf.GGUFReader does not.
    reader = handle
    expected = (
        (f"{prefix}.emb.timestep_embedder.linear_1", 256, width),
        (f"{prefix}.emb.timestep_embedder.linear_2", width, width),
        (f"{prefix}.linear", width, coefficient * width),
    )
    for stem, in_features, out_features in expected:
        weight_name = stem + ".weight"
        _, dims, kind, _ = _entry(reader, weight_name)
        if len(dims) != 2 or tuple(map(int, dims)) != (in_features, out_features):
            raise ValueError(
                f"{weight_name}: GGUF dimensions {list(dims)}; expected "
                f"[{in_features}, {out_features}] (input, output)"
            )
        if kind not in (0, 30, 11, 13):
            raise ValueError(
                f"{weight_name}: unsupported GGUF type {GGML_TYPES.get(kind, kind)}"
            )
        bias_name = stem + ".bias"
        _, bias_dims, bias_kind, _ = _entry(reader, bias_name)
        if tuple(map(int, bias_dims)) != (out_features,):
            raise ValueError(
                f"{bias_name}: GGUF dimensions {list(bias_dims)}; expected [{out_features}]"
            )
        if bias_kind not in (0, 30, 11, 13):
            raise ValueError(
                f"{bias_name}: unsupported GGUF type {GGML_TYPES.get(bias_kind, bias_kind)}"
            )


def validate_checkpoint_schema(handle):
    """Header-only validation of all 48 LTX-2.3 blocks and global AdaLN modules."""
    # LTX-2.3 config: has_prompt_adaln=true and AV timestep scale=1000.
    # Reject incomplete global modulation schemas before loading Gemma/VAEs.
    for prefix, width, coefficient in (
        ("adaln_single", VIDEO_DIM, 9),
        ("audio_adaln_single", AUDIO_DIM, 9),
        ("av_ca_video_scale_shift_adaln_single", VIDEO_DIM, 4),
        ("av_ca_audio_scale_shift_adaln_single", AUDIO_DIM, 4),
        ("av_ca_a2v_gate_adaln_single", VIDEO_DIM, 1),
        ("av_ca_v2a_gate_adaln_single", AUDIO_DIM, 1),
        ("prompt_adaln_single", VIDEO_DIM, 2),
        ("audio_prompt_adaln_single", AUDIO_DIM, 2),
    ):
        _validate_global_adaln(handle, prefix, width, coefficient)
    reports = []
    for block_index in range(48):
        block = GGUFBlockWeights(handle, block_index)
        reports.append({
            "block": block_index,
            "tensors": block.block_tensor_count,
            "video_ff_hidden": block.video_ff_hidden,
            "audio_ff_hidden": block.audio_ff_hidden,
        })
    if len(reports) != 48 or any(item["tensors"] != 86 for item in reports):
        raise RuntimeError("LTX-2.3 cross-attention-AdaLN gated transformer schema validation failed")
    return {
        "blocks_checked": len(reports),
        "blocks_ok": sum(item["tensors"] == 86 for item in reports),
        "tensors_per_block": 86,
        "attention_gate_modules_per_block": 6,
        "cross_attention_adaln": True,
        "prompt_adaln": True,
        "av_ca_timestep_scale_multiplier": AV_CA_TIMESTEP_SCALE_MULTIPLIER,
    }


@torch.inference_mode()
def sample_block_swap(
    native_model,
    positive,
    video_template,
    audio_template,
    frame_rate,
    seed,
    causal_temporal_positioning=False,
    working_set_trim_interval=15,
    cancel_event=None,
    progress_callback=None,
    steps=None,
):
    if not isinstance(native_model,LTX2NativeRuntime): raise TypeError("Expected native GGUF runtime")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required; CPU fallback disabled")
    steps = distilled_step_count() if steps is None else int(steps)
    if steps < 1: raise ValueError("Sampling steps must be a positive integer.")
    if not isinstance(positive,(list,tuple)) or len(positive)!=1: raise ValueError("Expected one positive CONDITIONING entry")
    context=positive[0][0]; metadata=positive[0][1] if len(positive[0])>1 else {}; mask=metadata.get("attention_mask")
    if not isinstance(context,torch.Tensor) or context.ndim!=3 or context.shape[-1]!=(VIDEO_CONTEXT_DIM + AUDIO_CONTEXT_DIM): raise ValueError("Expected LTX-2.3 V2 AV context [B,T,6144] (video=4096, audio=2048)")
    if not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool or tuple(mask.shape)!=tuple(context.shape[:2]): raise ValueError("Expected boolean attention_mask [B,T]")
    def check_cancelled():
        if cancel_event is not None and cancel_event.is_set():
            raise LTX2GenerationCancelled("Generation interrupted by user")

    sampler_work_started = None

    def report_progress(step_index, block_index, label):
        if progress_callback is None:
            return
        completed_units = step_index * 48 + block_index
        total_units = int(steps) * 48
        eta_seconds = None
        if sampler_work_started is not None and completed_units > 0:
            sampler_elapsed = time.perf_counter() - sampler_work_started
            eta_seconds = max(
                0.0,
                (sampler_elapsed / completed_units) * (total_units - completed_units),
            )
        progress_callback({
            "percent": (completed_units / total_units) * 100.0,
            "step": f"{step_index + 1}/{int(steps)}",
            "block": f"{block_index}/48",
            "label": label,
            "elapsed": f"{time.perf_counter() - started:.1f}s",
            "eta_phase": "sampling",
            "eta_seconds": eta_seconds,
            "completed_units": completed_units,
            "total_units": total_units,
        })

    check_cancelled()
    started=time.perf_counter()
    video,audio=_make_noise(video_template,audio_template,seed)
    video_mask = _prepare_video_mask(video_template, video_template["samples"])
    image_latent = (
        video_template["samples"].to(device="cuda") if video_mask is not None else None
    )
    sigmas=_sigma_schedule(steps); handle=native_model.handle
    b=context.shape[0]
    if video["samples"].shape[0]!=b: raise ValueError("Latent and conditioning batch sizes differ")
    vc,ac=torch.split(context.to(device="cuda",dtype=torch.float32),[VIDEO_CONTEXT_DIM,AUDIO_CONTEXT_DIM],dim=-1)
    mask=mask.to(device="cuda").view(b,1,1,-1).contiguous()
    vs,as_=video["samples"],audio["samples"]
    vt,at,vcoords,acoords=_patchify(vs,as_,causal_temporal_positioning)
    vt=vt.to(device="cuda",dtype=torch.float32).contiguous(); at=at.to(device="cuda",dtype=torch.float32).contiguous()
    vcoords=vcoords.to(device="cuda",dtype=torch.float32); acoords=acoords.to(device="cuda",dtype=torch.float32)
    nv,na=vt.shape[1],at.shape[1]
    check_cancelled()
    setup=GGUFBlockWeights(handle,0)
    video_hidden=setup.global_linear("patchify_proj.weight",vt,128,VIDEO_DIM)
    audio_hidden=setup.global_linear("audio_patchify_proj.weight",at,128,AUDIO_DIM)
    # V2 feature extraction and 1D connectors have already projected and
    # conditioned each modality. The 2.3 config sets caption_proj_before_connector
    # and disables both caption-projection linear layers, so pass contexts through.
    vctx=vc.contiguous()
    actx=ac.contiguous()
    vpe=_rope(vcoords,VIDEO_DIM,32,[20,2048,2048]); ape=_rope(acoords,AUDIO_DIM,32,[20])
    vcross=_rope(vcoords[:,0:1]/float(frame_rate),64,32,[20]); across=_rope(acoords,64,32,[20])
    del vt,at,vc,ac,vcoords,acoords
    from .standalone_runtime.primitives import AudioPatchifier, SymmetricPatchifier
    # This sampler streams GGUF blocks directly and does not call the native
    # LTXAV transformer modules. Their forward hooks therefore never run.
    # Explicitly trim the Windows process working set as streamed mmap pages
    # are consumed, otherwise the 8.6 GiB checkpoint can accumulate as resident
    # mapped pages throughout the denoising loop.
    working_set_trim_interval = int(working_set_trim_interval)
    if not 0 <= working_set_trim_interval <= 48:
        raise ValueError("working_set_trim_interval must be between 0 (disabled) and 48")
    working_set_trimmer = getattr(native_model.model, "_ltx2_working_set_trimmer", None)
    if working_set_trimmer is not None:
        working_set_trimmer.interval = max(1, working_set_trim_interval)
        working_set_trimmer.completed = 0
        working_set_trimmer.trim_count = 0
    staging_pool = ReusableBlockStagingPool()
    try:
        for si,(sigma,sigma_next) in enumerate(zip(sigmas[:-1],sigmas[1:])):
            check_cancelled()
            report_progress(si, 0, f"Preparing step {si + 1}/{int(steps)}")
            step_started = time.perf_counter()
            model_vs = vs
            video_timestep_values = None
            if video_mask is not None:
                # Match the proven LTX-2 I2V path: preserved reference tokens
                # stay clean and are assigned timestep zero by the denoise mask.
                # Do not noise these tokens while their model timestep is zero.
                preserve = 1.0 - video_mask
                model_vs = vs.float() * video_mask + image_latent.float() * preserve
                model_vt, _, _, _ = _patchify(model_vs, as_, causal_temporal_positioning)
                video_hidden = setup.global_linear(
                    "patchify_proj.weight",
                    model_vt.to(device="cuda", dtype=torch.float32).contiguous(),
                    128, VIDEO_DIM,
                )
                from .standalone_runtime.primitives import SymmetricPatchifier
                mask_tokens, _ = SymmetricPatchifier(1, start_end=True).patchify(
                    video_mask[:, :1].contiguous()
                )
                video_timestep_values = mask_tokens.squeeze(-1).to(
                    device="cuda", dtype=torch.float32
                ) * float(sigma)
                del model_vt, mask_tokens
            modulation=_make_modulation(
                setup,b,nv,na,sigma,video_timestep_values=video_timestep_values
            )
            prep_elapsed = time.perf_counter() - step_started
            vo,ao=video_hidden,audio_hidden
            block_group_times = []
            block_group_started = time.perf_counter()
            if sampler_work_started is None:
                sampler_work_started = time.perf_counter()
            for bi in range(48):
                check_cancelled()
                bw=BlockSwapGGUFBlockWeights(handle,bi,staging_pool)
                vo,ao=bw.forward(vo,ao,vctx,actx,mask,vpe,ape,vcross,across,modulation=modulation)
                staged_block_bytes = bw.staged_bytes
                bw.release()
                del bw
                report_progress(si, bi + 1, f"Step {si + 1}/{int(steps)} - block {bi + 1}/48")
                if working_set_trimmer is not None and working_set_trim_interval > 0:
                    # Native transformer hooks are bypassed by this streamed sampler.
                    working_set_trimmer(None, None, None)
                if (bi+1)%4==0 or bi==47:
                    torch.cuda.synchronize()
                    block_group_times.append(time.perf_counter() - block_group_started)
                    block_group_started = time.perf_counter()
                    torch.cuda.empty_cache()
            check_cancelled()
            final=GGUFBlockWeights(handle,47)
            vtok=_final_stream(final,vo,"adaln_single","scale_shift_table","proj_out.weight",VIDEO_DIM,sigma)
            atok=_final_stream(final,ao,"audio_adaln_single","audio_scale_shift_table","audio_proj_out.weight",AUDIO_DIM,sigma)
            vp=SymmetricPatchifier(1,start_end=True); ap=AudioPatchifier(1,start_end=True)
            vv=vp.unpatchify(latents=vtok,output_height=vs.shape[3],output_width=vs.shape[4],output_num_frames=vs.shape[2],out_channels=128)
            av=ap.unpatchify(atok,channels=8,freq=16)
            if tuple(vv.shape)!=tuple(vs.shape) or tuple(av.shape)!=tuple(as_.shape): raise RuntimeError(f"Velocity latent shape mismatch: {tuple(vv.shape)} / {tuple(av.shape)}")
            next_v=[];next_a=[]
            video_x0 = (model_vs.float() - vv.float() * float(sigma)).to(vs.dtype).float()
            if video_mask is not None:
                video_x0 = video_x0 * video_mask + image_latent.float() * (1.0 - video_mask)
            video_deriv = (vs.float() - video_x0) / float(sigma)
            next_v = (vs.float() + video_deriv * (float(sigma_next) - float(sigma))).to(vs.dtype)
            audio_x0 = (as_.float() - av.float() * float(sigma)).to(as_.dtype).float()
            audio_deriv = (as_.float() - audio_x0) / float(sigma)
            next_a = (as_.float() + audio_deriv * (float(sigma_next) - float(sigma))).to(as_.dtype)
            if not torch.isfinite(next_v).all() or not torch.isfinite(next_a).all():
                raise RuntimeError("Euler update produced NaN/Inf")
            vs,as_=next_v,next_a
            report_progress(si, 48, f"Completed step {si + 1}/{int(steps)}")
            del modulation,vo,ao,final,vtok,atok,vv,av
            if si+1<len(sigmas)-1:
                if video_mask is None:
                    vt,at,_,_=_patchify(vs,as_,causal_temporal_positioning)
                    video_hidden=setup.global_linear("patchify_proj.weight",vt.to(device="cuda",dtype=torch.float32).contiguous(),128,VIDEO_DIM)
                    del vt
                else:
                    # The next iteration re-patchifies the masked model input.
                    video_hidden = None
                    del model_vs
                _,at,_,_=_patchify(vs,as_,causal_temporal_positioning)
                audio_hidden=setup.global_linear("audio_patchify_proj.weight",at.to(device="cuda",dtype=torch.float32).contiguous(),128,AUDIO_DIM)
                del at
            torch.cuda.empty_cache()
            step_elapsed = time.perf_counter() - step_started
            blocks_elapsed = sum(block_group_times)
            group_mean = blocks_elapsed / max(1, len(block_group_times))
            log.info(
                "[LTX-2.3 BETA-BLOCK-SWAP-PROFILE-01] step=%d/%d | prep=%.2fs | "
                "48 blocks=%.2fs (4-block groups mean=%.2fs max=%.2fs) | "
                "post-blocks=%.2fs | step-total=%.2fs",
                si + 1, int(steps), prep_elapsed, blocks_elapsed, group_mean,
                max(block_group_times, default=0.0),
                max(0.0, step_elapsed - prep_elapsed - blocks_elapsed),
                step_elapsed,
            )
    finally:
        del setup
        staging_pool.release()
        gc.collect()
        torch.cuda.empty_cache()
    check_cancelled()
    elapsed=time.perf_counter()-started
    trim_count = 0 if working_set_trimmer is None or working_set_trim_interval == 0 else working_set_trimmer.trim_count
    log.info("[LTX-2.3 BETA BLOCK-SWAP-01] %d steps | 48 blocks/step | seed=%d | fps=%.2f | causal=%s | I2V=%s | elapsed=%.1fs | Windows mmap trim interval=%d blocks | trims=%d | reusable CUDA staging slots=%d | pool=%.1f MiB | Beta-identical AV math", int(steps), int(seed), float(frame_rate), bool(causal_temporal_positioning), video_mask is not None, elapsed, working_set_trim_interval, trim_count, staging_pool.allocations, staging_pool.reserved_bytes / (1024 ** 2))
    return ({**video,"samples":vs},{**audio,"samples":as_})
