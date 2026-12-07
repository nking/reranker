import gc
import json
import logging
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from movie_lens_reranker.ListwiseSFTTrainer import (
    ListwiseSFTTrainer,
    RankerEmbeddingProjector,
)
from movie_lens_reranker.OnnxExportbleQwenReranker import OnnxExportableQwenReranker


def _log_export(msg: str, t0: Optional[float] = None) -> None:
    if t0 is not None:
        print(f"[Export] {msg} ({time.monotonic() - t0:.2f}s)", flush=True)
    else:
        print(f"[Export] {msg}", flush=True)


def _ensure_peft_torchao_compat() -> None:
    """Prevents PEFT >=0.21 from crashing on Kaggle's preinstalled torchao 0.10.0 during CPU LoRA merge."""
    try:
        import peft.import_utils as peft_import_utils

        peft_import_utils.is_torchao_available()
    except ImportError:
        try:
            import peft.import_utils as peft_import_utils

            peft_import_utils.is_torchao_available = lambda: False
        except Exception:
            pass
        try:
            import peft.tuners.lora.torchao as peft_lora_torchao

            peft_lora_torchao.is_torchao_available = lambda: False
        except Exception:
            pass


def _build_projector_from_state_dict(
    proj_state: Dict[str, torch.Tensor],
    emb_dim: int,
    hidden_size: int,
    device: Union[str, torch.device] = "cpu",
) -> RankerEmbeddingProjector:
    """Reconstructs `RankerEmbeddingProjector` (GATv2 projector + collab head + per-candidate readout head)."""
    float_state = {k: v.detach().cpu().float() for k, v in proj_state.items()}
    projector = RankerEmbeddingProjector(
        in_features=emb_dim,
        out_features=hidden_size,
        hidden_dim=int(float_state["fc1.weight"].shape[0]),
        num_candidates=int(float_state["slot_bias"].shape[0]),
        llm_head_hidden_dim=int(float_state["llm_fc1.weight"].shape[0]),
    )
    projector.load_state_dict(float_state)
    return projector.to(device=device, dtype=torch.float32).eval()


def _clamp_extreme_negative_fp32_constants(
    model: onnx.ModelProto,
    threshold: float = -1e10,
    clamp_val: float = -1e4,
) -> int:
    """
    Replaces FP32 sentinel mask values (e.g., `-3.4e38`) with `-1e4` before FP16 conversion
    so masked attention positions stay finite in FP16 and left-padded rows never produce NaN.
    """
    from onnx import numpy_helper

    clamped_count = 0

    def _clamp_tensor_proto(tp: onnx.TensorProto) -> bool:
        if tp.data_type != onnx.TensorProto.FLOAT:
            return False
        arr = numpy_helper.to_array(tp)
        if arr.size == 0 or not np.any(arr < threshold):
            return False
        clamped = np.where(arr < threshold, np.float32(clamp_val), arr).astype(
            np.float32
        )
        tp.CopyFrom(numpy_helper.from_array(clamped, name=tp.name))
        return True

    for init in model.graph.initializer:
        if _clamp_tensor_proto(init):
            clamped_count += 1

    for node in model.graph.node:
        if node.op_type in ("Constant", "ConstantOfShape"):
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.HasField("t"):
                    if _clamp_tensor_proto(attr.t):
                        clamped_count += 1
                elif node.op_type == "Constant" and attr.name == "value_float":
                    if attr.f < threshold:
                        attr.f = float(clamp_val)
                        clamped_count += 1
                elif node.op_type == "Constant" and attr.name == "value_floats":
                    changed = False
                    for idx, val in enumerate(attr.floats):
                        if val < threshold:
                            attr.floats[idx] = float(clamp_val)
                            changed = True
                    if changed:
                        clamped_count += 1

    return clamped_count


def _cast_target_dtype(node: onnx.NodeProto) -> Optional[int]:
    if node.op_type != "Cast":
        return None
    for attr in node.attribute:
        if attr.name == "to":
            return int(attr.i)
    return None


def _deduplicate_cast_nodes(model: onnx.ModelProto) -> int:
    """Collapses duplicate `Cast` nodes created by `convert_float_to_float16` on shared FP16 tensors."""
    graph = model.graph
    graph_output_names = {out.name for out in graph.output}

    canonical_by_key: Dict[Tuple[str, int], str] = {}
    rewire_map: Dict[str, str] = {}
    duplicate_indices = set()

    for idx, node in enumerate(graph.node):
        to_dtype = _cast_target_dtype(node)
        if to_dtype is None or len(node.input) != 1 or len(node.output) != 1:
            continue
        in_name, out_name = node.input[0], node.output[0]
        key = (in_name, to_dtype)
        if key not in canonical_by_key:
            canonical_by_key[key] = out_name
        elif out_name not in graph_output_names:
            duplicate_indices.add(idx)
            if out_name != canonical_by_key[key]:
                rewire_map[out_name] = canonical_by_key[key]

    if not duplicate_indices:
        return 0

    def _resolve(name: str) -> str:
        seen = set()
        cur = name
        while cur in rewire_map and cur not in seen:
            seen.add(cur)
            cur = rewire_map[cur]
        return cur

    if rewire_map:
        for idx, node in enumerate(graph.node):
            if idx in duplicate_indices:
                continue
            for i, inp_name in enumerate(node.input):
                if inp_name in rewire_map:
                    node.input[i] = _resolve(inp_name)

    removed_tensors = set(rewire_map.keys())
    kept_nodes = [
        node for idx, node in enumerate(graph.node) if idx not in duplicate_indices
    ]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    seen_vi = set()
    kept_vi = []
    for vi in graph.value_info:
        if vi.name in removed_tensors or vi.name in seen_vi:
            continue
        seen_vi.add(vi.name)
        kept_vi.append(vi)
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    return len(duplicate_indices)


def _ensure_unique_node_names(model: onnx.ModelProto) -> int:
    """Guarantees unique non-empty node names and deduplicates `value_info` entries."""
    graph = model.graph
    seen_names = set()
    renamed = 0
    for node in graph.node:
        if not node.name:
            continue
        if node.name in seen_names:
            base = node.name
            suffix = 1
            candidate = f"{base}__dup{suffix}"
            while candidate in seen_names:
                suffix += 1
                candidate = f"{base}__dup{suffix}"
            node.name = candidate
            renamed += 1
        seen_names.add(node.name)

    seen_vi = set()
    kept_vi = []
    for vi in graph.value_info:
        if vi.name in seen_vi:
            continue
        seen_vi.add(vi.name)
        kept_vi.append(vi)
    if len(kept_vi) != len(graph.value_info):
        del graph.value_info[:]
        graph.value_info.extend(kept_vi)
    return renamed


def _remove_fp16_cast_bridges(model: onnx.ModelProto) -> int:
    """Eliminates redundant `Cast(FP16) -> Cast(FP32)` pairs inserted between consecutive FP32-blocked nodes."""
    graph = model.graph
    graph_output_names = {out.name for out in graph.output}

    fp16_cast_by_out: Dict[str, Tuple[onnx.NodeProto, str]] = {}
    for node in graph.node:
        if (
            _cast_target_dtype(node) == onnx.TensorProto.FLOAT16
            and len(node.input) == 1
            and len(node.output) == 1
            and "cast_to_fp16" in node.name
        ):
            fp16_cast_by_out[node.output[0]] = (node, node.input[0])

    rewire_map: Dict[str, str] = {}
    fp32_casts_to_remove = set()
    for idx, node in enumerate(graph.node):
        if (
            _cast_target_dtype(node) == onnx.TensorProto.FLOAT
            and len(node.input) == 1
            and len(node.output) == 1
            and node.input[0] in fp16_cast_by_out
            and node.output[0] not in graph_output_names
        ):
            _, orig_fp32_input = fp16_cast_by_out[node.input[0]]
            rewire_map[node.output[0]] = orig_fp32_input
            fp32_casts_to_remove.add(idx)

    if not rewire_map:
        return 0

    def _resolve(name: str) -> str:
        seen = set()
        cur = name
        while cur in rewire_map and cur not in seen:
            seen.add(cur)
            cur = rewire_map[cur]
        return cur

    for idx, node in enumerate(graph.node):
        if idx in fp32_casts_to_remove:
            continue
        for i, inp_name in enumerate(node.input):
            if inp_name in rewire_map:
                node.input[i] = _resolve(inp_name)

    still_used = set(graph_output_names)
    for idx, node in enumerate(graph.node):
        if idx in fp32_casts_to_remove:
            continue
        still_used.update(node.input)

    indices_to_remove = set(fp32_casts_to_remove)
    for idx, node in enumerate(graph.node):
        if idx in indices_to_remove:
            continue
        if (
            len(node.output) == 1
            and node.output[0] in fp16_cast_by_out
            and node.output[0] not in still_used
        ):
            indices_to_remove.add(idx)

    removed_tensors = set(rewire_map.keys())
    for idx in indices_to_remove:
        removed_tensors.update(graph.node[idx].output)

    kept_nodes = [
        node for idx, node in enumerate(graph.node) if idx not in indices_to_remove
    ]
    del graph.node[:]
    graph.node.extend(kept_nodes)

    kept_vi = [vi for vi in graph.value_info if vi.name not in removed_tensors]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)
    return len(rewire_map)


def _convert_onnx_fp32_to_fp16(
    fp32_model: onnx.ModelProto,
    node_block_list: Optional[List[str]] = None,
) -> onnx.ModelProto:
    """
    Converts an FP32 ONNX graph to mixed-precision FP16 while preserving FP32 I/O and
    keeping RMSNorm/LayerNorm, attention mask Add + Softmax, LogSoftmax, `/projector/`,
    and `/candidate_head/` continuously in FP32.
    """
    try:
        from onnxruntime.transformers import float16 as ort_fp16
    except ImportError:
        from onnxconverter_common import float16 as ort_fp16

    clamped = _clamp_extreme_negative_fp32_constants(fp32_model)
    if clamped > 0:
        _log_export(
            f"  Clamped {clamped} extreme negative FP32 mask constant(s) to -1e4 before FP16 conversion"
        )

    extra_blocked_ops = [
        "Softmax",
        "LogSoftmax",
        "Pow",
        "ReduceMean",
        "Sqrt",
        "LayerNormalization",
        "SkipLayerNormalization",
    ]
    default_blocked = list(getattr(ort_fp16, "DEFAULT_OP_BLOCK_LIST", []))
    op_block_list = list(dict.fromkeys(default_blocked + extra_blocked_ops))

    producer_by_output = {
        out: node for node in fp32_model.graph.node for out in node.output
    }
    softmax_input_nodes = set()
    for node in fp32_model.graph.node:
        if node.op_type in ("Softmax", "LogSoftmax"):
            stack = list(node.input)
            while stack:
                inp = stack.pop()
                prod = producer_by_output.get(inp)
                if (
                    prod is not None
                    and prod.op_type == "Add"
                    and prod.name not in softmax_input_nodes
                ):
                    softmax_input_nodes.add(prod.name)
                    if node.op_type == "LogSoftmax":
                        stack.extend(prod.input)

    blocked_nodes = list(node_block_list or [])
    blocked_set = set(blocked_nodes)
    for node in fp32_model.graph.node:
        name = node.name
        name_lower = name.lower()
        if (
            "projector" in name_lower
            or "candidate_head" in name_lower
            or "layernorm" in name_lower
            or "/norm/" in name_lower
            or "rotary" in name_lower
            or name in softmax_input_nodes
        ) and name not in blocked_set:
            blocked_nodes.append(name)
            blocked_set.add(name)

    fp16_model = ort_fp16.convert_float_to_float16(
        fp32_model,
        keep_io_types=True,
        op_block_list=op_block_list,
        node_block_list=blocked_nodes if blocked_nodes else None,
    )
    if (n_dedup := _deduplicate_cast_nodes(fp16_model)) > 0:
        _log_export(f"  Deduplicated {n_dedup} shared Cast node(s)")
    if (n_bridges := _remove_fp16_cast_bridges(fp16_model)) > 0:
        _log_export(f"  Removed {n_bridges} redundant FP16->FP32 cast bridges")
    if (n_renamed := _ensure_unique_node_names(fp16_model)) > 0:
        _log_export(f"  Disambiguated {n_renamed} duplicate node name(s)")
    return fp16_model


def _compute_safe_smoothquant_scales(
    s_x: torch.Tensor,
    s_w: torch.Tensor,
    alpha: float,
    min_scale: float = 0.15,
    max_scale: float = 6.0,
) -> torch.Tensor:
    med_x = float(s_x.median().item())
    s_x_safe = s_x.clamp(min=max(1e-2, 0.1 * med_x))
    s_w_safe = s_w.clamp(min=1e-4)
    scales = s_x_safe.pow(alpha) / s_w_safe.pow(1.0 - alpha)
    geo_mean = scales.log().mean().exp()
    return (scales / geo_mean).clamp(min=min_scale, max=max_scale)


@torch.no_grad()
def apply_smoothquant_smoothing(
    qwen_model: nn.Module,
    act_max: Dict[str, torch.Tensor],
    alpha: float = 0.5,
) -> nn.Module:
    """
    SmoothQuant (Xiao et al., ICML 2023): migrates activation outliers into weights
    across `input_layernorm -> [q,k,v]_proj` and `post_attention_layernorm -> [gate,up]_proj`.
    (`down_proj` stays in FP32 during dynamic W8A8 quantization.)
    """
    for idx, layer in enumerate(qwen_model.model.layers):
        prefix = f"model.layers.{idx}"

        q_key = f"{prefix}.self_attn.q_proj"
        if q_key in act_max:
            s_x = act_max[q_key].to(
                device=layer.input_layernorm.weight.device, dtype=torch.float32
            )
            w_cat = torch.cat(
                [
                    layer.self_attn.q_proj.weight.detach().float(),
                    layer.self_attn.k_proj.weight.detach().float(),
                    layer.self_attn.v_proj.weight.detach().float(),
                ],
                dim=0,
            )
            scales = _compute_safe_smoothquant_scales(
                s_x, w_cat.abs().amax(dim=0), alpha=alpha
            )
            layer.input_layernorm.weight.copy_(
                (layer.input_layernorm.weight.float() / scales).to(
                    layer.input_layernorm.weight.dtype
                )
            )
            for proj in (
                layer.self_attn.q_proj,
                layer.self_attn.k_proj,
                layer.self_attn.v_proj,
            ):
                proj.weight.copy_(
                    (proj.weight.float() * scales.unsqueeze(0)).to(proj.weight.dtype)
                )

        gate_key = f"{prefix}.mlp.gate_proj"
        if gate_key in act_max:
            s_x = act_max[gate_key].to(
                device=layer.post_attention_layernorm.weight.device, dtype=torch.float32
            )
            w_cat = torch.cat(
                [
                    layer.mlp.gate_proj.weight.detach().float(),
                    layer.mlp.up_proj.weight.detach().float(),
                ],
                dim=0,
            )
            scales = _compute_safe_smoothquant_scales(
                s_x, w_cat.abs().amax(dim=0), alpha=alpha
            )
            layer.post_attention_layernorm.weight.copy_(
                (layer.post_attention_layernorm.weight.float() / scales).to(
                    layer.post_attention_layernorm.weight.dtype
                )
            )
            for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                proj.weight.copy_(
                    (proj.weight.float() * scales.unsqueeze(0)).to(proj.weight.dtype)
                )

    return qwen_model


@torch.no_grad()
def _collect_channel_activation_stats(
    qwen_model: nn.Module,
    tokenizer: Any,
    calibration_prompts: Optional[List[str]],
    emb_token_id: int,
    top_k: int,
    ranker_emb_dim: int,
    projector: Optional[nn.Module] = None,
    calibration_embs: Optional[List[Any]] = None,
    max_calib_samples: int = 64,
    max_seq_len: int = 1024,
) -> Dict[str, torch.Tensor]:
    """Collects per-channel `max(|X|)` on `q_proj` and `gate_proj` for SmoothQuant."""
    t0 = time.monotonic()
    device = next(qwen_model.parameters()).device
    dtype = next(qwen_model.parameters()).dtype
    qwen_model.eval()

    act_max: Dict[str, torch.Tensor] = {}
    handles = []

    for name, mod in qwen_model.named_modules():
        if isinstance(mod, nn.Linear) and name.endswith(("q_proj", "gate_proj")):

            def _make_hook(layer_name: str):
                def _hook(m, inp, out):
                    flat = inp[0].detach().float().reshape(-1, inp[0].size(-1))
                    cur_max = flat.abs().amax(dim=0).cpu()
                    act_max[layer_name] = (
                        cur_max
                        if layer_name not in act_max
                        else torch.maximum(act_max[layer_name], cur_max)
                    )

                return _hook

            handles.append(mod.register_forward_hook(_make_hook(name)))

    prompts = (
        calibration_prompts[:max_calib_samples]
        if calibration_prompts and len(calibration_prompts) > 0
        else None
    )
    has_real_embs = (
        prompts is not None
        and calibration_embs is not None
        and len(calibration_embs) >= len(prompts)
    )
    _log_export(
        f"  Collecting activation stats on {device} "
        f"({len(prompts) if prompts else 4} samples, real_embs={has_real_embs})..."
    )

    try:
        if prompts is not None:
            orig_pad = tokenizer.padding_side
            tokenizer.padding_side = "left"
            try:
                for start in range(0, len(prompts), 8):
                    t_batch = time.monotonic()
                    end = min(start + 8, len(prompts))
                    enc = tokenizer(
                        prompts[start:end],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_seq_len,
                    )
                    input_ids = enc["input_ids"].to(device)
                    attention_mask = enc["attention_mask"].to(device)
                    inputs_embeds = qwen_model.model.embed_tokens(input_ids)

                    if projector is not None:
                        if has_real_embs and calibration_embs is not None:
                            batch_embs = torch.from_numpy(
                                np.asarray(calibration_embs[start:end], dtype=np.float32)
                            ).to(device)
                        else:
                            batch_embs = torch.zeros(
                                (input_ids.size(0), 1 + top_k, ranker_emb_dim),
                                device=device,
                                dtype=torch.float32,
                            )
                        proj = projector.to(device)(batch_embs).to(dtype=dtype)
                        mask = input_ids == emb_token_id
                        slot_idx = (mask.long().cumsum(dim=1) - 1).clamp(
                            min=0, max=top_k
                        )
                        gather_idx = slot_idx.unsqueeze(-1).expand(
                            -1, -1, proj.size(-1)
                        )
                        inputs_embeds = torch.where(
                            mask.unsqueeze(-1),
                            torch.gather(proj, dim=1, index=gather_idx),
                            inputs_embeds,
                        )

                    qwen_model.model(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    _log_export(
                        f"    Calib batch {end}/{len(prompts)} (seq_len={input_ids.size(1)})",
                        t0=t_batch,
                    )
            finally:
                tokenizer.padding_side = orig_pad
        else:
            dummy_ids = torch.randint(10, 1000, (4, 64), device=device)
            qwen_model.model(
                input_ids=dummy_ids,
                attention_mask=torch.ones_like(dummy_ids),
                use_cache=False,
            )
    finally:
        for h in handles:
            h.remove()

    _log_export("  Completed activation stats collection", t0=t0)
    return act_max


def _quantize_onnx_model(
    fp32_onnx_path: str,
    final_onnx_path: str,
    quantize_mode: str,
) -> str:
    """
    Applies target precision / quantization mode:
      - `fp32` / `none`: unquantized FP32
      - `fp16`: mixed-precision FP16 (FP32 I/O + RMSNorm + LogSoftmax + projector/head)
      - `awq_w4a16` / `awq` / `int4`: mixed-precision FP16 graph -> 4-bit MatMulNBits (W4A16)
      - `smoothquant_w8a8` / `smoothquant` / `int8`: SmoothQuant dynamic per-token W8A8
        (`reduce_range=True`, protecting `projector`, `candidate_head`, boundary layers, and `down_proj`)
    """
    t0 = time.monotonic()
    mode = quantize_mode.lower()

    if mode in ("fp32", "none"):
        if fp32_onnx_path != final_onnx_path:
            shutil.move(fp32_onnx_path, final_onnx_path)
        size_mb = os.path.getsize(final_onnx_path) / (1024 * 1024)
        _log_export(f"  Saved unquantized FP32 ONNX ({size_mb:.1f} MB)", t0=t0)
        return final_onnx_path

    if mode == "fp16":
        _log_export(f"  Converting ONNX graph to mixed-precision FP16 -> {final_onnx_path}...")
        fp32_proto = onnx.load(fp32_onnx_path)
        fp16_proto = _convert_onnx_fp32_to_fp16(fp32_proto)
        del fp32_proto
        onnx.save(fp16_proto, final_onnx_path)
        del fp16_proto
        if fp32_onnx_path != final_onnx_path and os.path.exists(fp32_onnx_path):
            os.remove(fp32_onnx_path)
        gc.collect()
        size_mb = os.path.getsize(final_onnx_path) / (1024 * 1024)
        _log_export(f"  Finished FP16 conversion ({size_mb:.1f} MB)", t0=t0)
        return final_onnx_path

    is_w4 = mode in ("int4", "awq", "awq_w4a16")
    is_w8 = mode in ("int8", "smoothquant", "smoothquant_w8a8")
    if not (is_w4 or is_w8):
        raise ValueError(
            f"Unsupported quantize_mode='{quantize_mode}'. "
            "Expected one of: fp32, none, fp16, awq_w4a16, smoothquant_w8a8."
        )

    _log_export(f"  Quantizing ONNX graph ({mode}) -> {final_onnx_path}...")
    model_proto = onnx.load(fp32_onnx_path)
    num_layers = max(
        (
            int(part.split(".")[1]) + 1
            for node in model_proto.graph.node
            for part in node.name.split("/")
            if part.startswith("layers.") and part.split(".")[1].isdigit()
        ),
        default=0,
    )
    last_layer_tag = f"layers.{num_layers - 1}/" if num_layers > 2 else None

    fp32_head_nodes: List[str] = []
    excluded_nodes: List[str] = []
    for node in model_proto.graph.node:
        node_lower = node.name.lower()
        if "projector" in node.name or "candidate_head" in node.name:
            fp32_head_nodes.append(node.name)
            excluded_nodes.append(node.name)
        elif "layers.0/" in node.name or (
            last_layer_tag is not None and last_layer_tag in node.name
        ):
            excluded_nodes.append(node.name)
        elif is_w8 and (
            "down_proj" in node_lower
            or (
                node.op_type == "MatMul"
                and "self_attn" in node_lower
                and "proj" not in node_lower
            )
        ):
            excluded_nodes.append(node.name)

    root_logger = logging.getLogger()
    prev_log_level = root_logger.level
    root_logger.setLevel(logging.WARNING)
    try:
        if is_w4:
            _log_export("  Converting backbone to FP16 before 4-bit quantization (W4A16)...")
            model_fp16 = _convert_onnx_fp32_to_fp16(
                model_proto, node_block_list=fp32_head_nodes
            )
            del model_proto
            gc.collect()
            quantizer = MatMulNBitsQuantizer(
                model=model_fp16,
                bits=4,
                block_size=32,
                is_symmetric=False,
                nodes_to_exclude=excluded_nodes,
            )
            quantizer.process()
            _ensure_unique_node_names(quantizer.model.model)
            quantizer.model.save_model_to_file(
                final_onnx_path, use_external_data_format=False
            )
            del quantizer, model_fp16
        else:
            del model_proto
            gc.collect()
            quantize_dynamic(
                model_input=fp32_onnx_path,
                model_output=final_onnx_path,
                weight_type=QuantType.QInt8,
                per_channel=True,
                reduce_range=True,
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=excluded_nodes,
                extra_options={"MatMulConstBOnly": True},
            )
    finally:
        root_logger.setLevel(prev_log_level)

    if fp32_onnx_path != final_onnx_path and os.path.exists(fp32_onnx_path):
        os.remove(fp32_onnx_path)
    gc.collect()
    size_mb = os.path.getsize(final_onnx_path) / (1024 * 1024)
    _log_export(f"  Finished quantization ({mode}, {size_mb:.1f} MB)", t0=t0)
    return final_onnx_path


def _run_torch_onnx_export(
    wrapper: torch.nn.Module,
    dummy_args: tuple,
    output_onnx_path: str,
) -> None:
    """Exports `wrapper` to ONNX opset 17 while silencing TorchScript deprecation/tracer noise."""
    t0 = time.monotonic()
    _log_export(
        f"  Running torch.onnx.export (opset=17, dynamo=False) -> {output_onnx_path}..."
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings("ignore", message=".*Exporting aten::index operator.*")
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                dummy_args,
                output_onnx_path,
                input_names=["input_ids", "attention_mask", "ranker_embs"],
                output_names=["candidate_log_probs"],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "seq_len"},
                    "attention_mask": {0: "batch_size", 1: "seq_len"},
                    "ranker_embs": {0: "batch_size"},
                    "candidate_log_probs": {0: "batch_size"},
                },
                opset_version=17,
                do_constant_folding=True,
                dynamo=False,
            )
    size_mb = os.path.getsize(output_onnx_path) / (1024 * 1024)
    _log_export(f"  Finished torch.onnx.export ({size_mb:.1f} MB)", t0=t0)


def save_reusable_checkpoint(
    trained_trainer: ListwiseSFTTrainer,
    tokenizer: Any,
    checkpoint_dir: str,
    base_model_id: str,
    emb_token_id: int,
    candidate_token_ids: List[int],
    top_k: int,
    ranker_emb_dim: int,
    candidate_labels: List[str],
    include_ranker_embeddings: bool = True,
    extra_metadata: Optional[Dict[str, Any]] = None,
    training_hyperparams_path: Optional[str] = None,
    query_yaml_path: Optional[str] = None,
    passages_yaml_path: Optional[str] = None,
) -> str:
    """
    Saves a portable checkpoint containing trained LoRA adapters,
    `ranker_projector.safetensors` (GATv2 projector + collab head + per-candidate readout head),
    tokenizer, prompt YAMLs, and `reranker_config.json`.
    """
    t0 = time.monotonic()
    _log_export(f"Saving portable checkpoint -> {checkpoint_dir}...")
    os.makedirs(checkpoint_dir, exist_ok=True)
    tokenizer.save_pretrained(checkpoint_dir)
    trained_trainer.save_model(checkpoint_dir)

    unwrapped = trained_trainer._unwrap_model()
    proj_state = {
        k: v.detach().cpu().float().contiguous()
        for k, v in unwrapped.ranker_emb_projector.state_dict().items()
    }
    save_file(proj_state, os.path.join(checkpoint_dir, "ranker_projector.safetensors"))

    config_payload: Dict[str, Any] = {
        "base_model_id": base_model_id,
        "top_k": int(top_k),
        "candidate_labels": list(candidate_labels),
        "candidate_token_ids": [int(x) for x in candidate_token_ids],
        "emb_token_id": int(emb_token_id),
        "ranker_emb_dim": int(ranker_emb_dim),
        "include_ranker_embeddings": bool(include_ranker_embeddings),
        "readout_mode": "per_candidate",
    }
    if extra_metadata:
        config_payload.update(extra_metadata)

    with open(
        os.path.join(checkpoint_dir, "reranker_config.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(config_payload, f, indent=2)

    if training_hyperparams_path and os.path.exists(training_hyperparams_path):
        shutil.copyfile(
            training_hyperparams_path,
            os.path.join(checkpoint_dir, "training_hyperparameters.json"),
        )
    for yaml_path in (query_yaml_path, passages_yaml_path):
        if yaml_path and os.path.exists(yaml_path):
            shutil.copyfile(
                yaml_path, os.path.join(checkpoint_dir, Path(yaml_path).name)
            )

    _log_export(f"Saved portable checkpoint to {checkpoint_dir}", t0=t0)
    return checkpoint_dir


def _build_triton_artifacts(
    merged_qwen: nn.Module,
    projector_cpu: RankerEmbeddingProjector,
    tokenizer: Any,
    emb_token_id: int,
    candidate_token_ids: List[int],
    top_k: int,
    ranker_emb_dim: int,
    candidate_labels: List[str],
    triton_model_dir: str,
    include_ranker_embeddings: bool = True,
    quantize_mode: str = "fp32",
    calibration_prompts: Optional[List[str]] = None,
    calibration_embs: Optional[List[Any]] = None,
    smoothquant_alpha: float = 0.5,
    training_hyperparams_path: Optional[str] = None,
    yaml_paths: Optional[List[Path]] = None,
) -> str:
    t0 = time.monotonic()
    version_dir = os.path.join(triton_model_dir, "1")
    os.makedirs(version_dir, exist_ok=True)
    tokenizer.save_pretrained(triton_model_dir)

    mode = quantize_mode.lower()
    if mode in ("smoothquant", "smoothquant_w8a8"):
        act_max = _collect_channel_activation_stats(
            qwen_model=merged_qwen,
            tokenizer=tokenizer,
            calibration_prompts=calibration_prompts,
            emb_token_id=emb_token_id,
            top_k=top_k,
            ranker_emb_dim=ranker_emb_dim,
            projector=projector_cpu if include_ranker_embeddings else None,
            calibration_embs=calibration_embs,
        )
        t_scale = time.monotonic()
        apply_smoothquant_smoothing(
            merged_qwen, act_max=act_max, alpha=smoothquant_alpha
        )
        _log_export(
            f"  Applied {mode} channel smoothing (alpha={smoothquant_alpha})",
            t0=t_scale,
        )

    onnx_wrapper = OnnxExportableQwenReranker(
        qwen_model=merged_qwen,
        projector=projector_cpu,
        emb_token_id=emb_token_id,
        top_k=top_k,
        include_ranker_embeddings=include_ranker_embeddings,
    ).eval()

    dummy_batch, dummy_seq = 2, 32
    dummy_input_ids = torch.ones((dummy_batch, dummy_seq), dtype=torch.long)
    dummy_input_ids[:, 2 : 2 + 1 + top_k] = emb_token_id
    dummy_attention_mask = torch.ones((dummy_batch, dummy_seq), dtype=torch.long)
    dummy_ranker_embs = torch.randn(
        (dummy_batch, 1 + top_k, ranker_emb_dim), dtype=torch.float32
    )

    tmp_fp32_onnx = os.path.join(version_dir, "_tmp_model_fp32.onnx")
    final_onnx_path = os.path.join(version_dir, "model.onnx")

    _run_torch_onnx_export(
        onnx_wrapper,
        (dummy_input_ids, dummy_attention_mask, dummy_ranker_embs),
        tmp_fp32_onnx,
    )
    del onnx_wrapper
    gc.collect()

    _quantize_onnx_model(
        fp32_onnx_path=tmp_fp32_onnx,
        final_onnx_path=final_onnx_path,
        quantize_mode=mode,
    )

    triton_kind = (
        "KIND_CPU" if mode in ("int8", "smoothquant", "smoothquant_w8a8") else "KIND_GPU"
    )
    config_pbtxt = (
        'name: "qwen-reranker"\n'
        'platform: "onnxruntime_onnx"\n'
        "max_batch_size: 32\n"
        "# Load all numeric subdirectories (or use { latest: { num_versions: 2 } } to cap RAM/VRAM)\n"
        "version_policy: { all: {} }\n"
        "input [\n"
        '  { name: "input_ids", data_type: TYPE_INT64, dims: [ -1 ] },\n'
        '  { name: "attention_mask", data_type: TYPE_INT64, dims: [ -1 ] },\n'
        f'  {{ name: "ranker_embs", data_type: TYPE_FP32, dims: [ {1 + top_k}, {ranker_emb_dim} ] }}\n'
        "]\n"
        "output [\n"
        f'  {{ name: "candidate_log_probs", data_type: TYPE_FP32, dims: [ {top_k} ] }}\n'
        "]\n"
        f"instance_group [{{ count: 1, kind: {triton_kind} }}]\n"
    )
    with open(os.path.join(triton_model_dir, "config.pbtxt"), "w") as f:
        f.write(config_pbtxt)

    with open(os.path.join(triton_model_dir, "reranker_config.json"), "w") as f:
        json.dump(
            {
                "top_k": top_k,
                "candidate_labels": candidate_labels,
                "candidate_token_ids": candidate_token_ids,
                "emb_token_id": int(emb_token_id),
                "ranker_emb_dim": ranker_emb_dim,
                "include_ranker_embeddings": bool(include_ranker_embeddings),
                "quantize_mode": mode,
                "readout_mode": "per_candidate",
            },
            f,
            indent=2,
        )

    if training_hyperparams_path and os.path.exists(training_hyperparams_path):
        shutil.copyfile(
            training_hyperparams_path,
            os.path.join(triton_model_dir, "training_hyperparameters.json"),
        )
    if yaml_paths:
        for path in yaml_paths:
            shutil.copy2(path, os.path.join(triton_model_dir, path.name))

    _log_export(f"Completed Triton bundle ({mode}) -> {triton_model_dir}", t0=t0)
    return final_onnx_path


def _load_merged_qwen_and_projector(
    checkpoint_dir: str,
    base_model_path: Optional[str],
    model_init_kwargs: Optional[Dict[str, Any]],
    device: Union[str, torch.device] = "cpu",
) -> Tuple[nn.Module, RankerEmbeddingProjector, Any, Dict[str, Any]]:
    """Shared helper: loads config, tokenizer, merged FP32 Qwen, and `RankerEmbeddingProjector`."""
    with open(
        os.path.join(checkpoint_dir, "reranker_config.json"), "r", encoding="utf-8"
    ) as f:
        cfg = json.load(f)

    resolved_base = base_model_path or cfg["base_model_id"]
    emb_dim = int(cfg["ranker_emb_dim"])
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)

    init_kwargs = dict(model_init_kwargs or {})
    init_kwargs["dtype"] = torch.float32
    init_kwargs["device_map"] = None
    init_kwargs["attn_implementation"] = "eager"
    if os.path.exists(str(resolved_base)):
        init_kwargs["local_files_only"] = True

    base_fp32 = AutoModelForCausalLM.from_pretrained(
        resolved_base, **init_kwargs
    ).to(device)
    _ensure_peft_torchao_compat()
    merged_qwen = PeftModel.from_pretrained(
        base_fp32, checkpoint_dir
    ).merge_and_unload()
    del base_fp32
    merged_qwen.eval()

    proj_file = os.path.join(checkpoint_dir, "ranker_projector.safetensors")
    if not os.path.exists(proj_file):
        raise FileNotFoundError(
            f"Missing ranker_projector.safetensors in checkpoint: {checkpoint_dir}"
        )
    projector = _build_projector_from_state_dict(
        load_file(proj_file),
        emb_dim=emb_dim,
        hidden_size=int(merged_qwen.config.hidden_size),
        device=device,
    )
    return merged_qwen, projector, tokenizer, cfg


def export_from_reusable_checkpoint(
    checkpoint_dir: str,
    triton_model_dir: str,
    base_model_path: Optional[str] = None,
    model_init_kwargs: Optional[Dict[str, Any]] = None,
    quantize_mode: str = "awq_w4a16",
    calibration_prompts: Optional[List[str]] = None,
    calibration_embs: Optional[List[Any]] = None,
    smoothquant_alpha: float = 0.5,
) -> str:
    """Reloads a portable checkpoint, merges LoRA on CPU, and exports a Triton ONNX bundle."""
    t_total = time.monotonic()
    _log_export(
        f"[{quantize_mode}] Starting export_from_reusable_checkpoint -> {triton_model_dir}"
    )

    merged_qwen, projector_cpu, tokenizer, cfg = _load_merged_qwen_and_projector(
        checkpoint_dir=checkpoint_dir,
        base_model_path=base_model_path,
        model_init_kwargs=model_init_kwargs,
        device="cpu",
    )

    hyperparams_path = os.path.join(checkpoint_dir, "training_hyperparameters.json")
    if not os.path.exists(hyperparams_path):
        hyperparams_path = None
    yaml_paths = list(Path(checkpoint_dir).glob("*.yaml"))

    try:
        out_path = _build_triton_artifacts(
            merged_qwen=merged_qwen,
            projector_cpu=projector_cpu,
            tokenizer=tokenizer,
            emb_token_id=int(cfg["emb_token_id"]),
            candidate_token_ids=[int(x) for x in cfg["candidate_token_ids"]],
            top_k=int(cfg["top_k"]),
            ranker_emb_dim=int(cfg["ranker_emb_dim"]),
            candidate_labels=list(cfg["candidate_labels"]),
            triton_model_dir=triton_model_dir,
            include_ranker_embeddings=bool(cfg.get("include_ranker_embeddings", True)),
            quantize_mode=quantize_mode,
            calibration_prompts=calibration_prompts,
            calibration_embs=calibration_embs,
            smoothquant_alpha=smoothquant_alpha,
            training_hyperparams_path=hyperparams_path,
            yaml_paths=yaml_paths,
        )
    finally:
        del merged_qwen, projector_cpu
        gc.collect()

    _log_export(
        f"[{quantize_mode}] Finished export_from_reusable_checkpoint", t0=t_total
    )
    return out_path


def load_reusable_checkpoint_in_memory(
    checkpoint_dir: str,
    base_model_path: Optional[str] = None,
    model_init_kwargs: Optional[Dict[str, Any]] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[OnnxExportableQwenReranker, Any, Dict[str, Any]]:
    """Loads a saved portable checkpoint directly into memory as an `OnnxExportableQwenReranker`."""
    t0 = time.monotonic()
    _log_export(
        f"Loading portable checkpoint into memory on {device} from {checkpoint_dir}..."
    )
    merged_qwen, projector, tokenizer, cfg = _load_merged_qwen_and_projector(
        checkpoint_dir=checkpoint_dir,
        base_model_path=base_model_path,
        model_init_kwargs=model_init_kwargs,
        device=device,
    )
    in_memory_model = (
        OnnxExportableQwenReranker(
            qwen_model=merged_qwen,
            projector=projector,
            emb_token_id=int(cfg["emb_token_id"]),
            top_k=int(cfg["top_k"]),
            include_ranker_embeddings=bool(cfg.get("include_ranker_embeddings", True)),
        )
        .to(device)
        .eval()
    )
    _log_export("Loaded portable checkpoint into memory", t0=t0)
    return in_memory_model, tokenizer, cfg
