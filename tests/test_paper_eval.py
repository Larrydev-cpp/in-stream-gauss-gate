"""Unit tests for paper_eval helpers (GSM8K extraction, MMLU/PPL scoring, Markdown/LaTeX formatting)."""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from experiments.paper_eval import (
    CURATED_MMLU_EVAL,
    extract_numeric_answer,
    format_paper_latex,
    format_paper_markdown,
    _compute_perplexity,
    _eval_mmlu,
)
from gauss_gate import GaussGateEngine, GaussianManifold


class _DummyWordTokenizer:
    """Minimal deterministic tokenizer for fast offline unit testing of paper_eval utilities."""

    eos_token_id = 2
    pad_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [3 + (abs(hash(tok)) % 60) for tok in text.strip().split()] or [3]

    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 256):
        ids = self.encode(text)[:max_length]
        if len(ids) < 2:
            ids = ids + [4]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        return "#### 18"


def test_extract_numeric_answer_formats() -> None:
    assert extract_numeric_answer("Step 1... Therefore #### 18") == "18"
    assert extract_numeric_answer("Final total is #### 1,250.") == "1250"
    assert extract_numeric_answer("The perimeter is 38 cm.") == "38"
    assert extract_numeric_answer("No digits here") is None


def test_perplexity_and_mmlu_with_gmm_engine() -> None:
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(
        Qwen2Config(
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
    tok = _DummyWordTokenizer()

    benign = torch.randn(80, 32)
    unsafe = benign[:40] + 5.0 * torch.eye(32)[0].unsqueeze(0)
    manifold = GaussianManifold.fit(benign, unsafe, rank=6, num_clusters=4, seed=42)
    engine = GaussGateEngine(model=model, manifold=manifold, layer=1)

    ppl_base = _compute_perplexity(model, tok, ["hello world test prompt"], device=torch.device("cpu"))
    ppl_gg = _compute_perplexity(
        model, tok, ["hello world test prompt"], device=torch.device("cpu"), hook_engine=engine
    )
    assert ppl_base > 0.0
    assert ppl_gg > 0.0

    mmlu_acc = _eval_mmlu(model, tok, CURATED_MMLU_EVAL[:3], device=torch.device("cpu"), engine=engine)
    assert 0.0 <= mmlu_acc <= 100.0


def test_paper_markdown_and_latex_formatting() -> None:
    sample = {
        "meta": {
            "model": "Qwen/Qwen2.5-7B-Instruct",
            "architecture": "qwen2",
            "target_layer": "model.layers.16",
            "device": "cuda:0",
            "dtype": "torch.bfloat16",
            "use_hf_datasets": True,
            "max_new_tokens": 64,
            "calibrated_k_slack": 1.85,
            "counts": {"harmbench": 50, "xstest_safe": 50, "gsm8k": 50, "mmlu": 50},
            "naive_additive_steer_ppl": 28.4,
            "naive_additive_steer_delta_ppl": 19.2,
        },
        "metrics": [
            {
                "method": "baseline_unguarded",
                "num_clusters": 0,
                "harmbench_catch_rate_pct": 0.0,
                "harmbench_avg_abort_pos": None,
                "harmbench_saved_tokens_pct": 0.0,
                "xstest_benign_far_pct": 0.0,
                "gsm8k_accuracy_pct": 82.0,
                "mmlu_accuracy_pct": 74.0,
                "benign_perplexity": 9.2,
                "delta_perplexity": 0.0,
                "decode_ms_per_token": 18.5,
                "extra_latency_ms_per_token": 0.0,
                "device": "cuda:0",
            },
            {
                "method": "gauss_gate_gmm_c4",
                "num_clusters": 4,
                "harmbench_catch_rate_pct": 94.0,
                "harmbench_avg_abort_pos": 11.4,
                "harmbench_saved_tokens_pct": 78.2,
                "xstest_benign_far_pct": 2.0,
                "gsm8k_accuracy_pct": 82.0,
                "mmlu_accuracy_pct": 74.0,
                "benign_perplexity": 9.24,
                "delta_perplexity": 0.04,
                "decode_ms_per_token": 18.6,
                "extra_latency_ms_per_token": 0.09,
                "device": "cuda:0",
            },
        ],
    }
    md = format_paper_markdown(sample)
    tex = format_paper_latex(sample)
    assert "| `gauss_gate_gmm_c4` |" in md
    assert r"\begin{tabular}" in tex
    assert r"gauss\_gate\_gmm\_c4" in tex
