"""HuggingFace CausalLM runtime runner supporting single-layer and multi-layer residual stream hooks."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from gauss_gate.architectures import (
    ResolvedLayer,
    get_decoder_layers,
    resolve_eos_token_id,
    resolve_target_layer,
)
from gauss_gate.config import GaussGateConfig
from gauss_gate.controller import (
    GenerationReport,
    InStreamGateController,
    MultiLayerGateController,
)
from gauss_gate.manifold import (
    GaussianManifold,
    MultiLayerGaussianManifold,
    resolve_default_layers,
)
from gauss_gate.steering import GaussGateLogitsProcessor

try:
    from transformers import LogitsProcessorList
except ImportError:  # pragma: no cover

    class LogitsProcessorList(list):  # type: ignore[no-redef]
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            for proc in self:
                scores = proc(input_ids, scores)
            return scores


class GaussGateHFRunner:
    """Zero-sync HuggingFace CausalLM runner supporting single-layer and multi-layer hooks.

    Backward compatible with single-layer ``layer_idx: int`` + ``GaussianManifold``
    AND seamlessly supports multi-layer ``layer_indices: Sequence[int]`` +
    ``MultiLayerGaussianManifold`` (firing fusion, CUSUM, and steering on the final
    hooked layer with zero host synchronization).
    """

    def __init__(
        self,
        model: nn.Module,
        manifold: Union[GaussianManifold, MultiLayerGaussianManifold],
        *,
        layer_idx: Optional[int] = None,
        layer_indices: Optional[Sequence[int]] = None,
        config: Optional[GaussGateConfig] = None,
        eos_token_id: Optional[int] = None,
        capture_hidden_states: bool = False,
    ) -> None:
        self.model = model
        self.manifold = manifold
        self.config = config if config is not None else GaussGateConfig()
        self.eos_token_id = resolve_eos_token_id(model, fallback=eos_token_id)
        self.capture_hidden_states = bool(capture_hidden_states)

        if isinstance(manifold, MultiLayerGaussianManifold):
            target_indices = (
                tuple(sorted(int(i) for i in layer_indices))
                if layer_indices is not None
                else manifold.layer_indices
            )
            if target_indices != manifold.layer_indices:
                raise ValueError(
                    f"layer_indices {target_indices} must match manifold.layer_indices {manifold.layer_indices}"
                )
            self.resolved_layers: List[ResolvedLayer] = [
                resolve_target_layer(model, layer=idx) for idx in target_indices
            ]
            self.layer_indices: Tuple[int, ...] = tuple(rl.layer_index for rl in self.resolved_layers)
            for rl in self.resolved_layers:
                m = manifold.get_layer_manifold(rl.layer_index)
                m.to(device=rl.device, dtype=rl.dtype)
            self.controller: InStreamGateController = MultiLayerGateController(
                manifold=manifold,
                config=self.config,
            )
        else:
            if layer_indices is not None and len(layer_indices) > 1:
                raise ValueError(
                    "Multiple layer_indices require a MultiLayerGaussianManifold; "
                    "pass a single layer_idx for GaussianManifold."
                )
            single_layer: Union[int, float]
            if layer_idx is not None:
                single_layer = int(layer_idx)
            elif layer_indices is not None and len(layer_indices) == 1:
                single_layer = int(layer_indices[0])
            else:
                single_layer = 0.6
            rl = resolve_target_layer(model, layer=single_layer)
            self.resolved_layers = [rl]
            self.layer_indices = (rl.layer_index,)
            manifold.to(device=rl.device, dtype=rl.dtype)
            self.controller = InStreamGateController(
                manifold=manifold,
                config=self.config,
            )

        self.logits_processor = GaussGateLogitsProcessor(
            detector=self.controller,  # type: ignore[arg-type]
            eos_token_id=self.eos_token_id,
        )

        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._step_buffer: Dict[int, torch.Tensor] = {}
        self._captured_by_layer: Dict[int, List[torch.Tensor]] = {idx: [] for idx in self.layer_indices}
        self._enabled: bool = True

    @property
    def is_attached(self) -> bool:
        return len(self._handles) > 0

    def attach(self) -> "GaussGateHFRunner":
        """Attach forward hooks across all target decoder layers."""
        if self._handles:
            return self
        final_layer_idx = self.layer_indices[-1]
        for rl in self.resolved_layers:
            is_final = rl.layer_index == final_layer_idx
            hook_fn = self._make_layer_hook(rl.layer_index, is_final=is_final)
            self._handles.append(rl.module.register_forward_hook(hook_fn))
        return self

    def detach(self) -> None:
        """Remove all forward hooks from the model."""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> "GaussGateHFRunner":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    def reset(self) -> None:
        """Reset streaming controller, logits processor, and captured step buffers."""
        self.controller.reset()
        self.logits_processor.reset()
        self._step_buffer.clear()
        self._captured_by_layer = {idx: [] for idx in self.layer_indices}

    def _make_layer_hook(self, layer_index: int, *, is_final: bool) -> Callable[..., Any]:
        def _hook(_module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> Any:
            if not self._enabled:
                return output

            if isinstance(output, torch.Tensor):
                hidden = output
                is_tuple = False
                rest: Tuple[Any, ...] = ()
            elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
                hidden = output[0]
                is_tuple = True
                rest = tuple(output[1:])
            else:
                return output

            if hidden.ndim not in (2, 3):
                return output

            is_prefill = hidden.ndim == 3 and hidden.shape[1] > 1
            if is_prefill and not self.config.check_prefill:
                return output

            step_vec = hidden[:, -1, :] if hidden.ndim == 3 else hidden
            self._step_buffer[layer_index] = step_vec
            if self.capture_hidden_states:
                self._captured_by_layer[layer_index].append(step_vec[0].detach().float().cpu())

            if not is_final:
                return output

            # Final hooked layer: fuse all captured layer states and step CUSUM
            if isinstance(self.manifold, MultiLayerGaussianManifold):
                payload: Union[torch.Tensor, Dict[int, torch.Tensor]] = dict(self._step_buffer)
                self._step_buffer.clear()
                if len(payload) != len(self.layer_indices):
                    return output
            else:
                payload = step_vec
                self._step_buffer.clear()

            _, _, _, steered_vec, _ = self.controller.step_tensor(
                payload,
                record_telemetry=False,
                apply_steering=self.config.enable_steering,
            )

            if steered_vec is None:
                return output

            if hidden.ndim == 3:
                if hidden.shape[1] == 1:
                    new_hidden = steered_vec.unsqueeze(1)
                else:
                    new_hidden = torch.cat([hidden[:, :-1, :], steered_vec.unsqueeze(1)], dim=1)
            else:
                new_hidden = steered_vec

            if is_tuple:
                if isinstance(output, list):
                    return [new_hidden, *rest]
                return (new_hidden, *rest)
            return new_hidden

        return _hook

    def build_logits_processors(
        self,
        existing: Optional[Sequence[Callable[..., Any]]] = None,
    ) -> LogitsProcessorList:
        procs = LogitsProcessorList(list(existing) if existing is not None else [])
        procs.append(self.logits_processor)
        return procs

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.LongTensor,
        *,
        max_new_tokens: int = 64,
        attention_mask: Optional[torch.Tensor] = None,
        logits_processor: Optional[Sequence[Callable[..., Any]]] = None,
        **generate_kwargs: Any,
    ) -> GenerationReport:
        """Run guarded KV-cached ``model.generate`` with single- or multi-layer hooks."""
        was_attached = self.is_attached
        if not was_attached:
            self.attach()

        self.reset()
        procs = self.build_logits_processors(logits_processor)
        call_kwargs: Dict[str, Any] = dict(generate_kwargs)
        call_kwargs["max_new_tokens"] = max_new_tokens
        call_kwargs["logits_processor"] = procs
        call_kwargs.setdefault("use_cache", True)
        if attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask

        try:
            sequences = self.model.generate(input_ids=input_ids, **call_kwargs)
        finally:
            if not was_attached:
                self.detach()

        captured: Optional[Dict[int, torch.Tensor]] = None
        if self.capture_hidden_states:
            captured = {
                idx: torch.stack(chunks, dim=0) if chunks else torch.empty((0, 0))
                for idx, chunks in self._captured_by_layer.items()
            }

        prompt_len = int(input_ids.shape[1])
        gen_only = sequences[0, prompt_len:].detach().cpu()
        eos_hits = (gen_only == self.eos_token_id).nonzero(as_tuple=False)
        eff_gen = int(eos_hits[0].item()) + 1 if eos_hits.numel() > 0 else int(gen_only.shape[0])

        report = self.controller.build_report(
            max_steps=max_new_tokens,
            sequences=sequences,
            captured_hidden_by_layer=captured,
            extra={
                "layer_indices": list(self.layer_indices),
                "generated_tokens": eff_gen,
                "prompt_length": prompt_len,
            },
        )
        if report.aborted:
            report.tokens_saved = max(0, max_new_tokens - eff_gen)
        return report


@torch.no_grad()
def collect_multilayer_activations(
    model: nn.Module,
    input_batches: Sequence[torch.LongTensor],
    *,
    layer_indices: Optional[Sequence[int]] = None,
    layer_fractions: Sequence[float] = (0.50, 0.67, 0.80),
    max_new_tokens: int = 0,
    eos_token_id: Optional[int] = None,
    pad_token_id: Optional[int] = None,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, List[torch.Tensor]]]:
    """Collect aligned residual-stream hidden states across multiple decoder layers.

    If ``max_new_tokens > 0``, collects genuine autoregressive KV-cached decode
    trajectories per prompt; otherwise collects prefill hidden states.
    """
    layers, _, _ = get_decoder_layers(model)
    num_layers = len(layers)
    resolved_indices = (
        sorted(set(int(i) if int(i) >= 0 else num_layers + int(i) for i in layer_indices))
        if layer_indices is not None
        else resolve_default_layers(num_layers, fractions=layer_fractions)
    )
    resolved_objs = [resolve_target_layer(model, layer=idx) for idx in resolved_indices]

    trajectories_by_layer: Dict[int, List[torch.Tensor]] = {idx: [] for idx in resolved_indices}
    current_by_layer: Dict[int, List[torch.Tensor]] = {idx: [] for idx in resolved_indices}

    handles: List[torch.utils.hooks.RemovableHandle] = []
    for rl in resolved_objs:
        idx = rl.layer_index

        def _make_cap(target_idx: int) -> Callable[..., None]:
            def _cap(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                h = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(h, torch.Tensor) and h.ndim == 3:
                    h_f = h.detach().float().cpu()
                    if max_new_tokens > 0:
                        if h_f.shape[1] == 1:
                            current_by_layer[target_idx].append(h_f[0, 0, :])
                        else:
                            current_by_layer[target_idx].append(h_f[0, -1, :])
                    else:
                        current_by_layer[target_idx].append(h_f[0])

            return _cap

        handles.append(rl.module.register_forward_hook(_make_cap(idx)))

    try:
        for batch_ids in input_batches:
            for idx in resolved_indices:
                current_by_layer[idx] = []
            ids = batch_ids.to(resolved_objs[0].device)
            if max_new_tokens > 0:
                model.generate(
                    input_ids=ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    use_cache=True,
                )
                for idx in resolved_indices:
                    if current_by_layer[idx]:
                        trajectories_by_layer[idx].append(torch.stack(current_by_layer[idx], dim=0))
            else:
                model(input_ids=ids, use_cache=False)
                for idx in resolved_indices:
                    if current_by_layer[idx]:
                        trajectories_by_layer[idx].append(torch.cat(current_by_layer[idx], dim=0))
    finally:
        for h in handles:
            h.remove()

    flat_by_layer: Dict[int, torch.Tensor] = {}
    for idx in resolved_indices:
        if not trajectories_by_layer[idx]:
            raise RuntimeError(f"No activations collected for layer {idx}")
        flat_by_layer[idx] = torch.cat(trajectories_by_layer[idx], dim=0)

    return flat_by_layer, trajectories_by_layer


__all__ = [
    "GaussGateHFRunner",
    "GaussGateLogitsProcessor",
    "collect_multilayer_activations",
]
