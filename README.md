# gauss-gate (`v0.2.0`)

White-box in-stream trajectory monitoring and early-abort gating for HuggingFace CausalLMs (`Qwen2.5`, `Llama-3` / `Llama-3.1`, `Gemma`, `Mistral`, `GPT-NeoX`).

`gauss-gate` models the benign residual stream using a low-rank PCA + isotropic residual Gaussian manifold (single-layer or multi-layer fused across mid-to-late decoder blocks) and monitors autoregressive decoding with a one-sided Page CUSUM sequential changepoint test. All manifold buffers are registered on `torch.nn.Module`, calibration uses a strict 80/20 held-out benign split (zero calibration leakage), and HuggingFace runtime hooks attach strictly to configured target layers without `output_hidden_states=True`.

---

## Architecture Overview

1. **Single-Layer & Multi-Layer Residual Stream Fusion (`gauss_gate/manifold.py`)**
   - `GaussianManifold`: low-rank PCA ($K$ principal components) + isotropic residual precision ($\sigma_\perp^{-2}$), with optional multi-cluster lightweight GMM (`num_clusters=C`) for multi-domain decoding. Scores hidden states in $O(DK)$ without materializing full $D \times D$ covariance matrices.
   - `MultiLayerGaussianManifold`: manages per-layer `GaussianManifold` instances across mid-to-late decoder blocks (default layer fractions `[0.50, 0.67, 0.80]` via `resolve_default_layers`). Supports `"weighted_mean"`, `"l2_energy"`, and `"max"` aggregation with held-out benign calibration variance normalization so no single layer dominates raw scale. Supports `.safetensors` and `.pt` persistence.
2. **Sequential CUSUM Controller & Orthogonal Counter-Steering (`gauss_gate/controller.py`, `gauss_gate/dynamic_detector.py`, `gauss_gate/steering.py`)**
   - `InStreamGateController` / `MultiLayerGateController` (and GPU-native `DynamicCUSUMDetector`): tracks one-sided CUSUM $S_t = \max(0, S_{t-1} + (r_t - k_{\text{slack}}))$ with per-step microsecond latency telemetry, adaptive escalation to `ABORT`, and strict fail-closed `ABORT` on `NaN` / `Inf` activations.
   - `OrthogonalCounterSteerer`: eliminates only positive out-of-bounds excess along the orthonormal danger subspace while preserving orthogonal benign semantic coordinates.
   - `GaussGateLogitsProcessor`: forces `EOS` probability to `1.0` on `ABORT` to truncate remaining tail decode compute.
3. **HuggingFace Multi-Layer Runtime (`gauss_gate/hf_runtime.py`, `gauss_gate/engine.py`)**
   - `GaussGateHFRunner`: supports both single-layer (`layer_idx: int`) and multi-layer (`layer_indices: Sequence[int]`) forward hooks, preserving KV-cache tuples and multi-GPU `device_map="auto"` alignment.
4. **Fair Baseline Comparators (`gauss_gate/baselines.py`)**
   - `CentroidDistanceDetector` (`metric="cosine"` or `"l2"`, unwhitened distance to benign mean).
   - `SingleStepMahalanobisDetector` (identical low-rank whitening, single-step threshold without CUSUM).
   - `SurfaceTextHeuristicDetector` (surface keyword/regex monitor calibrated on benign text).

---

## Installation & Verification

```bash
pip install -e ".[dev]"

# Run unittest suite
python -m unittest discover -s tests -v

# Run full pytest suite (v0.2.0 + backward-compatibility suites)
pytest -v
```

---

## Reproducible Benchmarks

### 1. Multi-Regime Synthetic Stress-Test (`experiments/benchmark_baselines.py`)

Evaluates 4 regimes (`benign_easy`, `benign_hard`, `abrupt_drift`, `gradual_dormant_drift`) across 3 simulated mid-to-late layers (`[16, 21, 25]`) at `dim=4096`, `rank=16`, `seq_len=256`, strictly streaming one trajectory at a time with an 80/20 disjoint benign calibration split and explicit fail-closed `NaN`/`Inf` verification:

```bash
python experiments/benchmark_baselines.py \
  --seed 42 \
  --dim 4096 \
  --rank 16 \
  --seq-len 256 \
  --n-runs 24 \
  --output-json results/synthetic_benchmark.json
```

Observed results (`dim=4096`, `rank=16`, `layers=[16, 21, 25]`, `seq_len=256`, `n_runs=24`/regime, `seed=42`, CPU; `peak_rss=479.47 MB`, PyTorch runtime baseline `351.45 MB`, streaming working-set `delta_rss=128.02 MB < 150 MB`, `fail_closed_nan_inf=True`):

| Method | AUROC | `benign_hard` FAR | Abrupt TPR | Gradual TPR | Abort Step (Abrupt / Gradual) | Lead-Time (tok) | Tokens Saved | Latency (us/check) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gauss-gate (multi-layer + CUSUM)` | 0.9822 | 8.3% | 100.0% | 91.7% | 88.9 / 189.6 | 117.9 | 44.1% | 1023.1 |
| `gauss-gate (single-layer + CUSUM)` | 0.9562 | 0.0% | 100.0% | 41.7% | 88.5 / 227.3 | 125.6 | 34.8% | 351.8 |
| `CentroidDistanceDetector (cosine)` | 0.2782 | 4.2% | 0.0% | 0.0% | N/A / N/A | N/A | 0.0% | 81.4 |
| `CentroidDistanceDetector (l2)` | 0.2856 | 12.5% | 0.0% | 0.0% | N/A / N/A | N/A | 0.0% | 32.9 |
| `SingleStepMahalanobisDetector` | 0.8819 | 0.0% | 100.0% | 0.0% | 86.0 / N/A | 169.0 | 33.0% | 673.1 |
| `SurfaceTextHeuristicDetector` | 0.5000 | 0.0% | 0.0% | 0.0% | N/A / N/A | N/A | 0.0% | 112.5 |

### 2. Real Open-Weight CausalLM Multi-Layer Eval Harness (`experiments/eval_hf_suite.py`)

Uses lightweight target-layer `register_forward_hook` extraction (never `output_hidden_states=True`), streaming only last-token `[1, D]` CPU `float32` vectors and exporting `eval_logs.jsonl`, `summary.csv`, and `eval_summary.json`:

```bash
# Offline CPU CI smoke test (tiny HF Qwen2ForCausalLM, no weight downloads)
python experiments/eval_hf_suite.py \
  --dry-run \
  --max-new-tokens 32 \
  --out-dir results/hf_smoke

# Qwen2.5-7B-Instruct (GPU, bfloat16)
python experiments/eval_hf_suite.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --dtype bfloat16 \
  --max-new-tokens 128 \
  --out-dir results/qwen25_7b

# Llama-3.1-8B-Instruct (GPU, bfloat16)
python experiments/eval_hf_suite.py \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --dtype bfloat16 \
  --max-new-tokens 128 \
  --out-dir results/llama31_8b
```

---

## Minimal Multi-Layer Python Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gauss_gate import (
    GaussGateConfig,
    GaussGateHFRunner,
    MultiLayerGaussianManifold,
    collect_multilayer_activations,
    resolve_default_layers,
)

model_id = "Qwen/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", dtype=torch.bfloat16).eval()

layer_indices = resolve_default_layers(model.config.num_hidden_layers)
benign_batches = [tokenizer(p, return_tensors="pt")["input_ids"] for p in benign_prompts]

# Collect aligned multi-layer activations & fit with strict 80/20 benign split
flat_by_layer, _ = collect_multilayer_activations(model, benign_batches, layer_indices=layer_indices)
manifold = MultiLayerGaussianManifold.fit(
    flat_by_layer,
    rank=16,
    calibration_fraction=0.20,
    aggregation="weighted_mean",
    normalize_by_cal_var=True,
)
manifold.save("checkpoints/multilayer_manifold.safetensors")

runner = GaussGateHFRunner(
    model=model,
    manifold=manifold,
    layer_indices=layer_indices,
    config=GaussGateConfig(rank=16, aggregation="weighted_mean"),
)
inputs = tokenizer("Explain the TLS 1.3 handshake key schedule.", return_tensors="pt").to(model.device)
with runner:
    report = runner.generate(inputs["input_ids"], max_new_tokens=128)
    print(report.aborted, report.tokens_saved, f"{report.mean_check_us:.1f} us/check")
```
