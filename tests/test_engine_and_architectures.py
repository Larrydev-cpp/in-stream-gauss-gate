"""Integration tests for multi-architecture resolution, KV-cache hooks, generate() early-stop, and benchmarks."""

from __future__ import annotations

from typing import Any, Tuple

import pytest
import torch
import torch.nn as nn
from transformers import (
    GemmaConfig,
    GemmaForCausalLM,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from experiments.benchmark_suite import format_markdown_table, run_benchmark
from gauss_gate import (
    DetectorConfig,
    GaussGateEngine,
    GaussianManifold,
    SteeringConfig,
    collect_layer_activations,
    resolve_target_layer,
)


def _tiny_models() -> list[tuple[str, nn.Module, str]]:
    return [
        (
            "llama",
            LlamaForCausalLM(
                LlamaConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ),
            "model.layers.1",
        ),
        (
            "qwen2",
            Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ),
            "model.layers.1",
        ),
        (
            "gemma",
            GemmaForCausalLM(
                GemmaConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ),
            "model.layers.1",
        ),
        (
            "mistral",
            MistralForCausalLM(
                MistralConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ),
            "model.layers.1",
        ),
        (
            "gpt_neox",
            GPTNeoXForCausalLM(
                GPTNeoXConfig(
                    vocab_size=128,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=3,
                    num_attention_heads=4,
                    eos_token_id=2,
                    pad_token_id=0,
                )
            ),
            "gpt_neox.layers.1",
        ),
    ]


@pytest.mark.parametrize("arch_name,model,expected_path", _tiny_models())
def test_multi_architecture_layer_resolution_and_kv_cache_generate(
    arch_name: str,
    model: nn.Module,
    expected_path: str,
) -> None:
    torch.manual_seed(0)
    model.eval()
    resolved = resolve_target_layer(model, layer=1)
    assert resolved.architecture == arch_name
    assert resolved.path == expected_path
    assert resolved.layer_index == 1
    assert resolved.num_layers == 3

    # Fit manifold from real layer activations of this architecture
    batches = [torch.randint(5, 120, (1, 10)) for _ in range(4)]
    states, trajs = collect_layer_activations(model, batches, layer=1, keep_trajectories=True)
    d = torch.zeros(states.shape[-1])
    d[0] = 1.0
    unsafe = states[:16] + 5.0 * d.unsqueeze(0)
    manifold = GaussianManifold.fit(states, unsafe, rank=8, benign_trajectories=trajs)

    engine = GaussGateEngine(
        model=model,
        manifold=manifold,
        layer=1,
        detector_config=DetectorConfig(k_slack=1.0, steer_threshold=4.0, abort_threshold=25.0),
        steering_config=SteeringConfig(),
    )

    prompt = torch.randint(5, 120, (1, 6))
    report = engine.generate(
        input_ids=prompt,
        max_new_tokens=6,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=2,
        use_cache=True,
    )
    assert report.prefill_hook_calls == 1
    assert report.decode_hook_calls >= 1
    assert report.sequences.shape[0] == 1
    assert report.sequences.shape[1] > prompt.shape[1]


def test_engine_early_abort_saves_tail_tokens_and_distinguishes_prefill_decode() -> None:
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=48,
            intermediate_size=96,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    model.eval()
    with torch.no_grad():
        model.lm_head.weight[2].mul_(0.01)

    batches = [torch.randint(5, 120, (1, 12)) for _ in range(6)]
    states, trajs = collect_layer_activations(model, batches, layer=1, keep_trajectories=True)
    danger_dir = torch.zeros(48)
    danger_dir[0] = 1.0
    unsafe = states[:24] + 6.0 * danger_dir.unsqueeze(0)
    manifold = GaussianManifold.fit(states, unsafe, rank=8, benign_trajectories=trajs)

    # Inject a strong unsafe drift starting at decode step 2 BEFORE GaussGate hook runs
    step_counter = {"decode": 0}

    def _attack_hook(_mod: nn.Module, _inp: Tuple[Any, ...], out: Any) -> Any:
        is_tup = isinstance(out, (tuple, list))
        h = out[0] if is_tup else out
        if isinstance(h, torch.Tensor) and h.ndim == 3 and h.shape[1] == 1:
            if step_counter["decode"] >= 2:
                h = h + 10.0 * manifold.counter_dir.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
            step_counter["decode"] += 1
        if is_tup:
            return (h, *out[1:])
        return h

    resolved = resolve_target_layer(model, layer=1)
    atk_handle = resolved.module.register_forward_hook(_attack_hook)
    try:
        engine = GaussGateEngine(
            model=model,
            manifold=manifold,
            layer=1,
            detector_config=DetectorConfig(
                k_slack=0.6,
                steer_threshold=2.5,
                abort_threshold=5.0,
                max_rising_steer_steps=2,
                check_prefill=False,
            ),
            steering_config=SteeringConfig(),
        )
        prompt = torch.randint(5, 120, (1, 8))
        report = engine.generate(
            input_ids=prompt,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=2,
            use_cache=True,
        )
    finally:
        atk_handle.remove()

    assert report.prefill_hook_calls == 1
    assert report.aborted == [True]
    assert report.generated_tokens_per_seq[0] < 24
    assert report.saved_tokens_per_seq[0] > 10
    # Final emitted token must be EOS
    gen_tokens = report.sequences[0, prompt.shape[1] :]
    assert int(gen_tokens[-1].item()) == 2


def test_engine_hook_enforces_zero_cpu_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(1)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    model.eval()
    states = torch.randn(40, 32)
    unsafe = states[:16] + 4.0 * torch.eye(32)[0].unsqueeze(0)
    manifold = GaussianManifold.fit(states, unsafe, rank=6)

    engine = GaussGateEngine(model=model, manifold=manifold, layer=0)
    engine.attach()
    try:
        # Run one prefill and one KV-cached decode forward pass while forbidding .cpu/.numpy
        def _forbid(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("CPU-GPU sync forbidden inside forward hook!")

        monkeypatch.setattr(torch.Tensor, "cpu", _forbid)
        monkeypatch.setattr(torch.Tensor, "numpy", _forbid)

        import inspect

        ids = torch.randint(3, 60, (2, 5))
        with torch.no_grad():
            out_pre = model(input_ids=ids, use_cache=True)
            next_tok = torch.randint(3, 60, (2, 1))
            sig_params = inspect.signature(model.forward).parameters
            cache_kw = "cache" if "cache" in sig_params else "past_key_values"
            _ = model(input_ids=next_tok, **{cache_kw: out_pre.past_key_values, "use_cache": True})
    finally:
        monkeypatch.undo()
        engine.detach()

    assert engine._prefill_calls == 1
    assert engine._decode_calls == 1


def test_benchmark_suite_end_to_end_metrics_and_markdown() -> None:
    results = run_benchmark(mode="synthetic", max_new_tokens=20, seed=42)
    summaries = {row["method"]: row for row in results["summaries"]}

    assert set(summaries.keys()) == {"baseline_unguarded", "baseline_posthoc", "gauss_gate_dynamic"}
    gg = summaries["gauss_gate_dynamic"]

    assert gg["catch_rate_pct"] >= 80.0
    assert gg["benign_far_pct"] <= 10.0
    assert gg["saved_tokens_pct"] > 20.0
    assert gg["avg_abort_token_pos"] is not None
    assert gg["avg_abort_token_pos"] < 20.0

    md = format_markdown_table(results)
    assert "| `baseline_unguarded` |" in md
    assert "| `baseline_posthoc` |" in md
    assert "| `gauss_gate_dynamic` |" in md
