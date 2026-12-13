"""Multi-architecture transformer layer resolution and multi-GPU device alignment.

Supports HuggingFace CausalLM architectures including:
  - Llama / Llama-2 / Llama-3 (``model.layers``)
  - Qwen2 / Qwen2.5 (``model.layers``)
  - Gemma / Gemma2 / Gemma3 (``model.layers``, ``language_model.model.layers``)
  - Mistral / Mixtral (``model.layers``)
  - GPT-NeoX (``gpt_neox.layers``)
  - Generic fallbacks (``transformer.h``, ``decoder.layers``, ``layers``)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


# Architecture family -> ordered candidate attribute paths to decoder ModuleList
ARCHITECTURE_LAYER_PATHS: dict[str, Tuple[str, ...]] = {
    "llama": ("model.layers", "layers"),
    "qwen2": ("model.layers", "layers"),
    "qwen2_moe": ("model.layers", "layers"),
    "qwen2_5": ("model.layers", "layers"),
    "qwen3": ("model.layers", "layers"),
    "gemma": ("model.layers", "language_model.model.layers", "layers"),
    "gemma2": ("model.layers", "language_model.model.layers", "layers"),
    "gemma3": ("language_model.model.layers", "model.layers", "layers"),
    "gemma3_text": ("model.layers", "layers"),
    "mistral": ("model.layers", "layers"),
    "mixtral": ("model.layers", "layers"),
    "gpt_neox": ("gpt_neox.layers", "layers"),
}

GENERIC_LAYER_PATHS: Tuple[str, ...] = (
    "model.layers",
    "language_model.model.layers",
    "gpt_neox.layers",
    "transformer.h",
    "model.decoder.layers",
    "decoder.layers",
    "layers",
)


@dataclass(frozen=True)
class ResolvedLayer:
    """Metadata and direct handle for the resolved transformer decoder block."""

    module: nn.Module
    layer_index: int
    num_layers: int
    architecture: str
    path: str
    device: torch.device
    dtype: torch.dtype


def _get_nested_attr(obj: object, dotted_path: str) -> Optional[object]:
    cur = obj
    for part in dotted_path.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def detect_architecture(model: nn.Module) -> str:
    """Infer normalized HuggingFace architecture family string."""
    cfg = getattr(model, "config", None)
    model_type = getattr(cfg, "model_type", None) if cfg is not None else None
    if isinstance(model_type, str) and model_type:
        return model_type.lower()

    cls_name = model.__class__.__name__.lower()
    for family in ("qwen2", "llama", "gemma3", "gemma2", "gemma", "mistral", "mixtral", "gptneox", "gpt_neox"):
        if family in cls_name:
            return "gpt_neox" if family == "gptneox" else family
    return "unknown"


def get_module_device_and_dtype(module: nn.Module) -> Tuple[torch.device, torch.dtype]:
    """Inspect a layer module to find its real resident device and floating dtype.

    Works seamlessly with HuggingFace ``device_map="auto"`` sharding across GPUs.
    """
    for param in module.parameters():
        if param.device.type != "meta":
            dtype = param.dtype if param.is_floating_point() else torch.float32
            return param.device, dtype
    for buf in module.buffers():
        if buf.device.type != "meta":
            dtype = buf.dtype if buf.is_floating_point() else torch.float32
            return buf.device, dtype
    return torch.device("cpu"), torch.float32


def get_decoder_layers(model: nn.Module) -> Tuple[nn.ModuleList, str, str]:
    """Locate the transformer decoder ``ModuleList`` across supported HF architectures.

    Returns:
        ``(layers_module_list, architecture_name, dotted_attribute_path)``
    """
    arch = detect_architecture(model)
    candidate_paths: list[str] = []

    if arch in ARCHITECTURE_LAYER_PATHS:
        candidate_paths.extend(ARCHITECTURE_LAYER_PATHS[arch])
    for p in GENERIC_LAYER_PATHS:
        if p not in candidate_paths:
            candidate_paths.append(p)

    # Also unwrap PEFT / DDP / DataParallel wrappers transparently
    roots: Sequence[Tuple[str, nn.Module]] = [("", model)]
    for wrapper_attr in ("module", "base_model", "model"):
        inner = getattr(model, wrapper_attr, None)
        if isinstance(inner, nn.Module) and inner is not model:
            roots = [*roots, (f"{wrapper_attr}.", inner)]

    for prefix, root in roots:
        for path in candidate_paths:
            candidate = _get_nested_attr(root, path)
            if isinstance(candidate, (nn.ModuleList, list, tuple)) and len(candidate) > 0:
                if isinstance(candidate[0], nn.Module):
                    return candidate, arch, f"{prefix}{path}"  # type: ignore[return-value]

    raise ValueError(
        f"Unable to locate transformer decoder layers for model '{model.__class__.__name__}' "
        f"(detected architecture='{arch}'). Tried paths: {candidate_paths}"
    )


def resolve_target_layer(
    model: nn.Module,
    layer: Union[int, float] = 0.6,
) -> ResolvedLayer:
    """Resolve a target decoder layer by integer index (supports negative) or fractional depth.

    Args:
        model: HuggingFace ``CausalLM`` or compatible PyTorch transformer model.
        layer: Either an integer layer index (e.g. ``16`` or ``-4``) or a float in
            ``(0.0, 1.0]`` specifying fractional depth (e.g. ``0.6`` -> 60% depth).
    """
    layers, arch, path = get_decoder_layers(model)
    num_layers = len(layers)

    if isinstance(layer, float):
        if not (0.0 <= layer <= 1.0):
            raise ValueError(f"Fractional layer depth must be in [0.0, 1.0], got {layer}")
        idx = min(num_layers - 1, max(0, int(round(layer * (num_layers - 1)))))
    elif isinstance(layer, int):
        idx = layer if layer >= 0 else num_layers + layer
        if not (0 <= idx < num_layers):
            raise IndexError(
                f"Layer index {layer} (resolved={idx}) out of range for model with {num_layers} layers"
            )
    else:
        raise TypeError(f"layer must be int or float, got {type(layer).__name__}")

    target_module = layers[idx]
    device, dtype = get_module_device_and_dtype(target_module)
    return ResolvedLayer(
        module=target_module,
        layer_index=idx,
        num_layers=num_layers,
        architecture=arch,
        path=f"{path}.{idx}",
        device=device,
        dtype=dtype,
    )


def resolve_eos_token_id(model: nn.Module, fallback: Optional[int] = None) -> int:
    """Resolve primary ``eos_token_id`` from model config / generation_config."""
    for cfg_name in ("generation_config", "config"):
        cfg = getattr(model, cfg_name, None)
        if cfg is None:
            continue
        eos = getattr(cfg, "eos_token_id", None)
        if isinstance(eos, (list, tuple)) and len(eos) > 0:
            return int(eos[0])
        if isinstance(eos, int):
            return eos
    if fallback is not None:
        return int(fallback)
    raise ValueError(
        "Could not determine eos_token_id from model.config or model.generation_config; "
        "pass eos_token_id explicitly."
    )
