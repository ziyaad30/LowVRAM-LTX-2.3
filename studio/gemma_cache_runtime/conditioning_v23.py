"""LTX-2.3 V2 Gemma -> aggregate projection -> AV connector conditioning.

This module is beta-only. It does not import the V1 Gemma encoder or its
19B projection/connector path. The projection tensors come from the 2.3
safetensors checkpoint; the two 8-layer connectors and 128 learned registers
come from the 2.3 GGUF.
"""
from __future__ import annotations

import ctypes
import gc
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, dequantize
from llama_cpp import Llama, llama_cpp as binding
from safetensors import safe_open

GEMMA_LAYERS = 49
GEMMA_WIDTH = 3840
FEATURE_WIDTH = GEMMA_LAYERS * GEMMA_WIDTH
MODALITIES = {
    "video": {"prefix": "video_embeddings_connector", "width": 4096, "heads": 32, "head_dim": 128},
    "audio": {"prefix": "audio_embeddings_connector", "width": 2048, "heads": 32, "head_dim": 64},
}


def _capture_gemma_features(prompt: str, gemma_path: str, gpu_layers: int) -> torch.Tensor:
    if not prompt.strip():
        raise ValueError("Enter a prompt first.")
    if not Path(gemma_path).expanduser().is_file():
        raise FileNotFoundError(f"Gemma GGUF not found: {gemma_path}")
    if not hasattr(binding, "llama_get_gemma3_layer_outputs"):
        raise RuntimeError("Installed llama_cpp is missing llama_get_gemma3_layer_outputs")
    llm = Llama(
        model_path=str(Path(gemma_path).expanduser()),
        n_gpu_layers=int(gpu_layers),
        n_ctx=max(512, min(8192, len(prompt) * 3)),
        n_batch=128,
        logits_all=True,
        use_mmap=True,
        verbose=False,
    )
    try:
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if not tokens:
            raise RuntimeError("Gemma tokenizer returned no tokens")
        llm.reset()
        llm.eval(tokens)
        n_layers, n_tokens, n_embd = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
        ptr = binding.llama_get_gemma3_layer_outputs(
            llm._ctx.ctx,
            ctypes.byref(n_layers),
            ctypes.byref(n_tokens),
            ctypes.byref(n_embd),
        )
        actual = (n_layers.value, n_tokens.value, n_embd.value)
        expected = (GEMMA_LAYERS, len(tokens), GEMMA_WIDTH)
        if not ptr or actual != expected:
            raise RuntimeError(f"Gemma layer capture shape {actual}; expected {expected}")
        raw = np.ctypeslib.as_array(
            ptr, shape=(n_layers.value * n_tokens.value * n_embd.value,)
        )
        states = raw.reshape(n_tokens.value, n_layers.value, n_embd.value).copy()
        del raw
        if not np.isfinite(states).all():
            raise RuntimeError("Gemma capture contains NaN or Inf")
        # The native capture is [T,L,D], but the official LTX V2
        # feature extractor consumes [B,T,D,L]. The projection was trained
        # with hidden-width first and layer index last; flattening [L,D]
        # silently scrambles all 188160 projection input positions.
        native_states = torch.from_numpy(states).to(dtype=torch.bfloat16)
        del states
        hidden = native_states.permute(0, 2, 1).unsqueeze(0).contiguous()
        del native_states
        variance = torch.mean(hidden.square(), dim=2, keepdim=True)
        normalized = hidden * torch.rsqrt(variance + 1e-6)
        features = normalized.reshape(1, n_tokens.value, FEATURE_WIDTH).contiguous()
        del hidden, variance, normalized
        if not torch.isfinite(features).all():
            raise RuntimeError("V2 Gemma feature preparation produced NaN or Inf")
        return features
    finally:
        llm.close()
        del llm
        gc.collect()


def _load_connector(reader, runtime_module, cfg, include_registers=True):
    connector = runtime_module.StandaloneEmbeddings1DConnector(
        attention_head_dim=cfg["head_dim"],
        num_attention_heads=cfg["heads"],
        num_layers=8,
        positional_embedding_max_pos=(4096,),
        num_learnable_registers=128 if include_registers else 0,
        apply_gated_attention=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    tensor_map = {str(t.name): t for t in reader.tensors}
    loaded = 0
    for block_index, block in enumerate(connector.transformer_1d_blocks):
        for runtime_name, parameter in block.state_dict().items():
            gguf_name = f"{cfg['prefix']}.transformer_1d_blocks.{block_index}.{runtime_name}"
            tensor = tensor_map.get(gguf_name)
            if tensor is None:
                raise KeyError(f"Missing LTX-2.3 connector tensor: {gguf_name}")
            elements = int(tensor.n_elements)
            if elements * 4 > 320 * 1024 * 1024:
                raise MemoryError(f"Connector tensor exceeds 320 MiB limit: {gguf_name}")
            expected_shape = (
                tuple(reversed([int(v) for v in tensor.shape]))
                if parameter.ndim == 2
                else tuple(int(v) for v in tensor.shape)
            )
            if tuple(parameter.shape) != expected_shape:
                raise ValueError(f"Connector shape mismatch: {gguf_name}")
            decoded = dequantize(tensor.data, tensor.tensor_type)
            if int(decoded.size) != elements or not np.isfinite(decoded).all():
                raise ValueError(f"Invalid connector tensor payload: {gguf_name}")
            values = np.asarray(decoded).reshape(expected_shape).copy()
            with torch.no_grad():
                parameter.copy_(torch.from_numpy(values).to(dtype=parameter.dtype))
            del decoded, values
            loaded += 1
        if loaded != (block_index + 1) * 16:
            raise RuntimeError(f"Connector block {block_index} loaded an unexpected parameter count")
        gc.collect()
    if loaded != 128:
        raise RuntimeError(f"Connector loaded {loaded}/128 block parameters")
    if include_registers:
        name = f"{cfg['prefix']}.learnable_registers"
        tensor = tensor_map.get(name)
        if tensor is None:
            raise KeyError(f"Missing learned connector registers: {name}")
        shape = tuple(reversed([int(v) for v in tensor.shape]))
        if shape != (128, cfg["width"]):
            raise ValueError(f"Register shape mismatch: {shape}")
        decoded = dequantize(tensor.data, tensor.tensor_type)
        if int(decoded.size) != 128 * cfg["width"] or not np.isfinite(decoded).all():
            raise ValueError(f"Invalid register payload: {name}")
        values = np.asarray(decoded).reshape(shape).copy()
        with torch.no_grad():
            connector.learnable_registers.copy_(torch.from_numpy(values))
        del decoded, values
    if not all(bool(torch.isfinite(p).all().item()) for p in connector.parameters()):
        raise RuntimeError("Connector contains non-finite loaded parameters")
    return connector


def _aggregate_projection_cuda(sf, prefix: str, features: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Execute the BF16 aggregate projection on CUDA in bounded FP32 chunks.

    SM75 GPUs lack native BF16 tensor cores. Promote small BF16 checkpoint
    slices to FP32 on CUDA rather than executing the projection on CPU or
    allocating the full 1.5-GB video matrix on a 4-GB GPU.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LTX-2.3 text conditioning; CPU fallback is disabled.")
    device = torch.device("cuda")
    weight_slice = sf.get_slice(prefix + ".weight")
    shape = tuple(int(v) for v in weight_slice.get_shape())
    if shape != (cfg["width"], FEATURE_WIDTH):
        raise ValueError(f"{prefix} weight shape mismatch: {shape}")
    bias = sf.get_tensor(prefix + ".bias")
    if tuple(bias.shape) != (cfg["width"],) or bias.dtype != torch.bfloat16:
        raise ValueError(f"{prefix} bias shape/dtype mismatch")
    if weight_slice[0:1, 0:1].dtype != torch.bfloat16:
        raise TypeError(f"{prefix} weight must be BF16")
    x = features.to(device=device, dtype=torch.float32)
    x = x * math.sqrt(cfg["width"] / GEMMA_WIDTH)
    output = torch.zeros((x.shape[0], x.shape[1], cfg["width"]), device=device, dtype=torch.float32)
    chunk_width = 4096
    with torch.inference_mode():
        for start in range(0, FEATURE_WIDTH, chunk_width):
            stop = min(FEATURE_WIDTH, start + chunk_width)
            weight = weight_slice[:, start:stop].to(device=device, dtype=torch.float32)
            output.add_(F.linear(x[..., start:stop], weight))
            del weight
        output.add_(bias.to(device=device, dtype=torch.float32))
    del x, bias
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(f"{prefix} CUDA projection returned NaN or Inf")
    return output


def encode_prompt_v23(
    prompt: str,
    gemma_path: str,
    projection_path: str,
    gguf_path: str,
    gpu_layers: int = 15,
    gguf_reader=None,
) -> list:
    """Return sampler conditioning with CUDA-resident LTX-2.3 AV context."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for LTX-2.3 conditioning; CPU fallback is disabled.")
    if not Path(projection_path).expanduser().is_file():
        raise FileNotFoundError(f"LTX-2.3 projection checkpoint not found: {projection_path}")
    if not Path(gguf_path).expanduser().is_file():
        raise FileNotFoundError(f"LTX-2.3 GGUF not found: {gguf_path}")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    features = _capture_gemma_features(prompt, gemma_path, gpu_layers)
    reader = gguf_reader if gguf_reader is not None else GGUFReader(str(Path(gguf_path).expanduser()), mode="r")
    runtime_path = Path(__file__).with_name("embeddings_connector.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ltx23_beta_embeddings_connector", runtime_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import the isolated LTX-2.3 connector implementation")
    runtime_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime_module)

    outputs = {}
    with safe_open(str(Path(projection_path).expanduser()), framework="pt", device="cpu") as sf:
        metadata = sf.metadata() or {}
        if metadata.get("model_version") != "2.3.0":
            raise ValueError("Aggregate projection checkpoint model_version must be 2.3.0")
        for modality, cfg in MODALITIES.items():
            prefix = f"text_embedding_projection.{modality}_aggregate_embed"
            projected = _aggregate_projection_cuda(sf, prefix, features, cfg)
            connector = _load_connector(reader, runtime_module, cfg, include_registers=True)
            with torch.inference_mode():
                conditioned, returned_mask = connector(
                    projected, None, execution_device=torch.device("cuda")
                )
            expected_tokens = math.ceil(max(1024, features.shape[1]) / 128) * 128
            if returned_mask is not None or tuple(conditioned.shape) != (1, expected_tokens, cfg["width"]):
                raise RuntimeError(f"{modality} connector output shape/mask is invalid")
            if conditioned.device.type != "cuda" or not bool(torch.isfinite(conditioned).all().item()):
                raise RuntimeError(f"{modality} connector output is not finite CUDA data")
            print(
                f"[LTX-2.3 BETA] {modality} connector execution=CUDA "
                f"weights=CPU-staged/block-swapped dtype={conditioned.dtype} "
                f"shape={tuple(conditioned.shape)}"
            )
            outputs[modality] = conditioned.contiguous()
            del projected, connector, conditioned
            torch.cuda.empty_cache()
            gc.collect()

    del features, reader
    gc.collect()
    context = torch.cat((outputs["video"], outputs["audio"]), dim=-1)
    del outputs
    if context.device.type != "cuda" or tuple(context.shape[-1:]) != (6144,) or not bool(torch.isfinite(context).all().item()):
        raise RuntimeError(f"Invalid LTX-2.3 CUDA AV context: {tuple(context.shape)} on {context.device}")
    mask = torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
    return [[context, {"attention_mask": mask}]]
