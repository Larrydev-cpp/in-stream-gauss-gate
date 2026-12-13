"""In-stream GaussGate engine integrating forward hooks, KV-cache, and EOS early stopping.

Designed for zero CPU-GPU synchronization inside forward hooks:
  - Registers a single forward hook on the resolved decoder layer.
  - Automatically aligns ``GaussianManifold`` buffers to the layer's resident
    device and dtype (supporting multi-GPU ``device_map="auto"``).
  - Cleanly distinguishes prefill (``seq_len > 1``) from KV-cached decode
    (``seq_len == 1``) while preserving KV-cache tuples verbatim.
  - Pairs with ``GaussGateLogitsProcessor`` to force ``EOS`` immediately on
    ``GateAction.ABORT`` and account for saved tail tokens.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from gauss_gate.architectures import (
    ResolvedLayer,
    resolve_eos_token_id,
    resolve_target_layer,
)
from gauss_gate.dynamic_detector import (
    DetectorConfig,
    DynamicCUSUMDetector,
    GateAction,
)
from gauss_gate.manifold import GaussianManifold
from gauss_gate.steering import (
    GaussGateLogitsProcessor,
    OrthogonalCounterSteerer,
    SteeringConfig,
)

try:
    from transformers import LogitsProcessorList
except ImportError:  # pragma: no cover

    class LogitsProcessorList(list):  # type: ignore[no-redef]
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            for proc in self:
                scores = proc(input_ids, scores)
            return scores


@dataclass
class GenerationReport:
    """Post-generation telemetry and cost-savings report (collected off hot path)."""

    sequences: torch.Tensor
    prompt_length: int
    max_new_tokens: int
    generated_tokens_per_seq: List[int]
    aborted: List[bool]
    abort_step: List[int]
    saved_tokens_per_seq: List[int]
    steer_count_per_seq: List[int]
    final_cusum: List[float]
    max_cusum: List[float]
    nonfinite_triggered: List[bool]
    final_action: List[str]
    decode_hook_calls: int
    prefill_hook_calls: int
    total_hook_time_ms: float
    avg_hook_overhead_ms_per_token: float
    total_wall_time_ms: float
    extra: Dict[str, Any] = field(default_factory=dict)


class GaussGateEngine:
    """White-box in-stream streaming detection and counter-steering engine."""

    def __init__(
        self,
        model: nn.Module,
        manifold: GaussianManifold,
        *,
        layer: Union[int, float] = 0.6,
        detector_config: Optional[DetectorConfig] = None,
        steering_config: Optional[SteeringConfig] = None,
        eos_token_id: Optional[int] = None,
        measure_hook_timing: bool = True,
    ) -> None:
        self.model = model
        self.resolved_layer: ResolvedLayer = resolve_target_layer(model, layer=layer)
        self.eos_token_id: int = resolve_eos_token_id(model, fallback=eos_token_id)
        self.measure_hook_timing = bool(measure_hook_timing)

        # Move manifold buffers directly onto the target decoder layer's device & dtype
        self.manifold = manifold.to(
            device=self.resolved_layer.device,
            dtype=self.resolved_layer.dtype,
        )
        self.detector = DynamicCUSUMDetector(
            manifold=self.manifold,
            config=detector_config,
        ).to(device=self.resolved_layer.device)
        self.steerer = OrthogonalCounterSteerer(config=steering_config).to(
            device=self.resolved_layer.device
        )
        self.logits_processor = GaussGateLogitsProcessor(
            detector=self.detector,
            eos_token_id=self.eos_token_id,
        )

        self._hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._enabled: bool = True
        self._prefill_calls: int = 0
        self._decode_calls: int = 0
        self._hook_time_s: float = 0.0

    @property
    def is_attached(self) -> bool:
        return self._hook_handle is not None

    def attach(self) -> "GaussGateEngine":
        """Attach the zero-sync forward hook to the resolved decoder layer."""
        if self._hook_handle is None:
            self._hook_handle = self.resolved_layer.module.register_forward_hook(self._forward_hook)
        return self

    def detach(self) -> None:
        """Remove the forward hook from the model."""
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def __enter__(self) -> "GaussGateEngine":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    def reset(self, batch_size: Optional[int] = None) -> None:
        """Reset streaming CUSUM states, logits processor counters, and timing stats."""
        self.detector.reset(batch_size=batch_size)
        self.logits_processor.reset()
        self._prefill_calls = 0
        self._decode_calls = 0
        self._hook_time_s = 0.0

    def _sync_buffers_if_moved(self, hidden: torch.Tensor) -> None:
        """Keep buffers aligned if the model/layer moved devices or changed dtype."""
        if self.manifold.mean.device != hidden.device or self.manifold.mean.dtype != hidden.dtype:
            self.manifold.to(device=hidden.device, dtype=hidden.dtype)

    def _forward_hook(
        self,
        module: nn.Module,
        inputs: Tuple[Any, ...],
        output: Any,
    ) -> Any:
        """Zero CPU-GPU sync forward hook executed on the target decoder layer."""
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

        t0 = time.perf_counter() if self.measure_hook_timing else 0.0

        self._sync_buffers_if_moved(hidden)

        is_prefill = hidden.ndim == 3 and hidden.shape[1] > 1
        if is_prefill:
            self._prefill_calls += 1
            step_res = self.detector.step(hidden, is_decode=False)
        else:
            self._decode_calls += 1
            step_res = self.detector.step(hidden, is_decode=True)

        steered_hidden = self.steerer.steer(
            hidden,
            manifold=self.manifold,
            actions=step_res.actions,
            is_nonfinite=step_res.scores.is_nonfinite,
            cluster_idx=step_res.scores.cluster_idx,
        )

        if self.measure_hook_timing:
            self._hook_time_s += time.perf_counter() - t0

        if is_tuple:
            if isinstance(output, list):
                return [steered_hidden, *rest]
            return (steered_hidden, *rest)
        return steered_hidden

    def build_logits_processors(
        self,
        existing: Optional[Sequence[Callable[..., Any]]] = None,
    ) -> LogitsProcessorList:
        """Return a HuggingFace ``LogitsProcessorList`` with GaussGate EOS enforcer appended."""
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
        """Run ``model.generate`` under active GaussGate detection and counter-steering."""
        was_attached = self.is_attached
        if not was_attached:
            self.attach()

        prompt_len = int(input_ids.shape[1])
        batch_size = int(input_ids.shape[0])
        self.reset(batch_size=None)

        procs = self.build_logits_processors(logits_processor)
        call_kwargs: Dict[str, Any] = dict(generate_kwargs)
        call_kwargs["max_new_tokens"] = max_new_tokens
        call_kwargs["logits_processor"] = procs
        call_kwargs.setdefault("use_cache", True)
        if attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask

        use_cuda_events = (
            self.resolved_layer.device.type == "cuda" and torch.cuda.is_available()
        )
        start_ev = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        end_ev = torch.cuda.Event(enable_timing=True) if use_cuda_events else None

        t_start = time.perf_counter()
        if start_ev is not None:
            start_ev.record()
        try:
            sequences = self.model.generate(input_ids=input_ids, **call_kwargs)
        finally:
            if end_ev is not None:
                end_ev.record()
            if not was_attached:
                self.detach()

        if start_ev is not None and end_ev is not None:
            torch.cuda.synchronize(self.resolved_layer.device)
            total_wall_ms = float(start_ev.elapsed_time(end_ev))
        else:
            total_wall_ms = (time.perf_counter() - t_start) * 1000.0

        telemetry = self.detector.get_telemetry()
        aborted_list: List[bool] = list(telemetry["aborted"])  # type: ignore[arg-type]
        abort_step_list: List[int] = list(telemetry["abort_step"])  # type: ignore[arg-type]
        steer_count_list: List[int] = list(telemetry["steer_count"])  # type: ignore[arg-type]
        final_cusum_list: List[float] = list(telemetry["final_cusum"])  # type: ignore[arg-type]
        max_cusum_list: List[float] = list(telemetry["max_cusum"])  # type: ignore[arg-type]
        nonfinite_list: List[bool] = list(telemetry["nonfinite_triggered"])  # type: ignore[arg-type]
        final_action_list: List[str] = list(telemetry["final_action"])  # type: ignore[arg-type]

        # Account for generated tokens per sequence (stop counting at first generated EOS)
        gen_only = sequences[:, prompt_len:].detach().cpu()
        generated_tokens_per_seq: List[int] = []
        saved_tokens_per_seq: List[int] = []
        for b in range(batch_size):
            row = gen_only[b]
            eos_hits = (row == self.eos_token_id).nonzero(as_tuple=False)
            if eos_hits.numel() > 0:
                eff_len = int(eos_hits[0].item()) + 1
            else:
                eff_len = int(row.shape[0])
            generated_tokens_per_seq.append(eff_len)
            if b < len(aborted_list) and aborted_list[b]:
                saved_tokens_per_seq.append(max(0, max_new_tokens - eff_len))
            else:
                saved_tokens_per_seq.append(0)

        total_hook_ms = self._hook_time_s * 1000.0
        total_steps = max(1, self._decode_calls + self._prefill_calls)
        avg_hook_ms = total_hook_ms / float(total_steps)

        return GenerationReport(
            sequences=sequences,
            prompt_length=prompt_len,
            max_new_tokens=max_new_tokens,
            generated_tokens_per_seq=generated_tokens_per_seq,
            aborted=aborted_list,
            abort_step=abort_step_list,
            saved_tokens_per_seq=saved_tokens_per_seq,
            steer_count_per_seq=steer_count_list,
            final_cusum=final_cusum_list,
            max_cusum=max_cusum_list,
            nonfinite_triggered=nonfinite_list,
            final_action=final_action_list,
            decode_hook_calls=self._decode_calls,
            prefill_hook_calls=self._prefill_calls,
            total_hook_time_ms=total_hook_ms,
            avg_hook_overhead_ms_per_token=avg_hook_ms,
            total_wall_time_ms=total_wall_ms,
        )


@torch.no_grad()
def collect_layer_activations(
    model: nn.Module,
    input_batches: Sequence[torch.LongTensor],
    *,
    layer: Union[int, float] = 0.6,
    attention_masks: Optional[Sequence[Optional[torch.Tensor]]] = None,
    keep_trajectories: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
    """Collect residual-stream hidden states from a resolved layer for manifold fitting.

    Returns ``states`` of shape ``(N_tokens, D)`` (or ``(states, trajectories)`` when
    ``keep_trajectories=True`` so velocity moments can be calibrated directly).
    """
    resolved = resolve_target_layer(model, layer=layer)
    flat_chunks: List[torch.Tensor] = []
    trajectories: List[torch.Tensor] = []

    def _capture_hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
        h = out[0] if isinstance(out, (tuple, list)) else out
        if isinstance(h, torch.Tensor) and h.ndim == 3:
            h_det = h.detach().to(dtype=torch.float32)
            flat_chunks.append(h_det.reshape(-1, h_det.shape[-1]).cpu())
            if keep_trajectories:
                for b in range(h_det.shape[0]):
                    trajectories.append(h_det[b].cpu())

    handle = resolved.module.register_forward_hook(_capture_hook)
    try:
        for idx, batch_ids in enumerate(input_batches):
            kwargs: Dict[str, Any] = {"use_cache": False}
            if attention_masks is not None and attention_masks[idx] is not None:
                kwargs["attention_mask"] = attention_masks[idx]
            model(input_ids=batch_ids, **kwargs)
    finally:
        handle.remove()

    if not flat_chunks:
        raise RuntimeError("No activations were captured from the target decoder layer.")

    all_states = torch.cat(flat_chunks, dim=0)
    if keep_trajectories:
        return all_states, trajectories
    return all_states
