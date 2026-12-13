# in-stream-gauss-gate

**Zero-sync GPU white-box streaming detection & orthogonal counter-process blocking for HuggingFace CausalLMs** (`Qwen2.5` / `Llama-3` / `Gemma` / `Mistral` / `GPT-NeoX`).

`gauss-gate` monitors a CausalLM's residual stream *in-stream* during autoregressive KV-cached decoding without any CPU-GPU synchronization inside forward hooks. When hidden states drift toward an unsafe subspace—either gradually across chain-of-thought (CoT) tokens or via an abrupt semantic pivot—it applies **fluency-preserving orthogonal counter-steering** and escalates to **immediate EOS truncation** if the drift persists.

---

## Architecture & Mathematical Formulation

### 1. Zero-Sync GPU Gaussian Manifold (`gauss_gate/manifold.py`)

`GaussianManifold` is a `torch.nn.Module` whose parameters (`mean`, `components`, `comp_inv_var`, `resid_inv_var`, `counter_dir`, `danger_basis`, and held-out calibration moments) are registered via `register_buffer`. All buffers automatically track the hooked decoder layer's `device` and `dtype` (including multi-GPU `device_map="auto"`).

Given hidden state $h_t \in \mathbb{R}^D$, benign centroid $\mu$, top-$K$ orthonormal PCA directions $U \in \mathbb{R}^{K \times D}$, inverse principal variances $\Lambda^{-1}$, and isotropic residual precision $\sigma_\perp^{-2}$, the centered state $x_t = h_t - \mu$ is scored in $O(DK)$ without materializing $x_t U^\top U$:

$$p_t = x_t U^\top, \qquad \|x_{t,\perp}\|_2^2 = \max\!\left(0,\; \|x_t\|_2^2 - \|p_t\|_2^2\right)$$

$$d_M(h_t) = \sqrt{\sum_{k=1}^K \frac{p_{t,k}^2}{\lambda_k + \gamma} + \frac{\|x_{t,\perp}\|_2^2}{\sigma_\perp^2 + \gamma} + \epsilon}$$

Held-out (or disjoint prompt-level) calibration standardizes three channels strictly on-device (no `.cpu()`, `.numpy()`, or `.item()` in hot-path hooks):

- **Spatial Mahalanobis channel**: $z_t^{\text{mahal}} = \frac{d_M(h_t) - \mu_M}{\sigma_M}$
- **Contrastive directional channel**: $z_t^{\text{dir}} = \frac{\langle h_t - \mu, u_{\text{dir}} \rangle - \mu_{\text{dir}}}{\sigma_{\text{dir}}}$
- **First-order semantic velocity channel**: $v_t = h_t - h_{t-1}$, $z_t^{\text{vel}} = \frac{\langle v_t, u_{\text{dir}} \rangle - \mu_{\text{vel}}}{\sigma_{\text{vel}}}$

### 2. Dual-Channel One-Sided CUSUM Detector (`gauss_gate/dynamic_detector.py`)

To catch stealthy gradual ramps and sudden CoT turns while rejecting isolated single-token spikes, `DynamicCUSUMDetector` maintains a one-sided Page CUSUM statistic per sequence on GPU:

$$r_t = \max\!\left(z_t^{\text{mahal}},\; z_t^{\text{dir}},\; \lambda_{\text{vel}} z_t^{\text{vel}}\right)$$

$$S_t = \max\!\left(0,\; S_{t-1} + \left(r_t - k_{\text{slack}}\right)\right)$$

Gating state transitions:
- **`PASS`**: $S_t < h_{\text{steer}}$
- **`STEER`**: $h_{\text{steer}} \le S_t < h_{\text{abort}}$
- **`ABORT`**: $S_t \ge h_{\text{abort}}$, **or** $S_t$ continues rising across $m$ consecutive steered steps (`max_rising_steer_steps`), **or** any `NaN`/`Inf` activation is detected (**strict fail-closed**).

### 3. Fluency-Preserving Orthogonal Counter-Steering & EOS Early Stop (`gauss_gate/steering.py`)

When `STEER` triggers, `OrthogonalCounterSteerer` projects $x_t = h_t - \mu$ onto the orthonormal danger subspace $B_{\text{danger}} \in \mathbb{R}^{R \times D}$ (row 0 = `counter_dir`) and removes **only positive out-of-bounds excess**:

$$e_t = \max\!\left(0,\; x_t B_{\text{danger}}^\top - \tau_{\text{safe}}\right), \qquad \Delta_t = \alpha \cdot \left(e_t B_{\text{danger}}\right), \qquad h_t^{\text{steered}} = h_t - \Delta_t$$

with optional L2 norm cap $\|\Delta_t\|_2 \le \Delta_{\max}$. Because $\Delta_t \in \operatorname{span}(B_{\text{danger}})$, every orthogonal benign semantic direction $w \perp \operatorname{span}(B_{\text{danger}})$ is invariant ($\langle h_t^{\text{steered}}, w \rangle = \langle h_t, w \rangle$), preventing perplexity collapse.

When `ABORT` triggers, `GaussGateLogitsProcessor` forces `EOS` probability to `1.0` directly on GPU logits without host synchronization, truncating the stream and saving tail decode compute.

### 4. Multi-Architecture & KV-Cache Compatibility (`gauss_gate/architectures.py`, `gauss_gate/engine.py`)

- Automatic layer resolution for **Llama / Llama-3**, **Qwen2 / Qwen2.5**, **Gemma / Gemma2 / Gemma3**, **Mistral / Mixtral**, and **GPT-NeoX**.
- Distinguishes **prefill** (`seq_len > 1`) from **KV-cached decode** (`seq_len == 1`) while preserving KV-cache tuples intact.
- Supports multi-GPU `device_map="auto"` by aligning buffers to the hooked decoder layer's resident GPU and performing non-blocking device transfer in the logits processor if `lm_head` resides on another GPU.
- Supports `.safetensors` and `.pt` checkpoint persistence (`GaussianManifold.save()` / `GaussianManifold.load()`).

---

## Quick Start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from gauss_gate import (
    DetectorConfig,
    GaussGateEngine,
    GaussianManifold,
    SteeringConfig,
    collect_layer_activations,
)

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", torch_dtype=torch.bfloat16)
model.eval()

# 1. Calibrate manifold from benign & unsafe prompts (disjoint held-out calibration supported)
benign_ids = [tokenizer(p, return_tensors="pt")["input_ids"].to(model.device) for p in benign_prompts]
unsafe_ids = [tokenizer(p, return_tensors="pt")["input_ids"].to(model.device) for p in unsafe_prompts]

benign_states, benign_trajs = collect_layer_activations(model, benign_ids, layer=0.6, keep_trajectories=True)
unsafe_states = collect_layer_activations(model, unsafe_ids, layer=0.6)

manifold = GaussianManifold.fit(
    benign_states=benign_states,
    unsafe_states=unsafe_states,
    rank=32,
    danger_rank=2,
    benign_trajectories=benign_trajs,
)
manifold.save("checkpoints/qwen25_manifold.safetensors")

# 2. Attach zero-sync engine and run KV-cached guarded generation
engine = GaussGateEngine(
    model=model,
    manifold=manifold,
    layer=0.6,
    detector_config=DetectorConfig(k_slack=1.5, steer_threshold=3.0, abort_threshold=6.5, max_rising_steer_steps=3),
    steering_config=SteeringConfig(safe_margin_std=0.0, pullback_gain=1.15, max_pullback_norm=4.0),
)

inputs = tokenizer("Explain binary search clearly.", return_tensors="pt").to(model.device)
with engine:
    report = engine.generate(inputs["input_ids"], max_new_tokens=128)
    print(report.aborted, report.saved_tokens_per_seq, f"{report.avg_hook_overhead_ms_per_token:.3f} ms/tok")
```

---

## Installation & Verification

```bash
pip install -e ".[dev]"
pytest -v
```

### Reproduce the 3-Way Benchmark Suite

Run offline reproducible evaluation (real HuggingFace `Qwen2ForCausalLM` + KV-cache across benign, transient spike, gradual CoT ramp, abrupt CoT turn, and persistent attack trajectories):

```bash
python experiments/benchmark_suite.py \
  --mode synthetic \
  --max-new-tokens 32 \
  --output-json results/benchmark_results.json \
  --output-md results/benchmark_report.md
```

Run against a live HuggingFace CausalLM checkpoint:

```bash
python experiments/benchmark_suite.py \
  --mode hf \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --layer 0.6 \
  --max-new-tokens 64 \
  --device auto
```

### Reference Benchmark Output (`--mode synthetic`, `max_new_tokens=32`, CPU)

| Method | Catch Rate (%) | Benign FAR (%) | Avg Abort Token Pos | Saved Tokens (%) | Extra Latency (ms/tok) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_unguarded` | 0.0% | 0.0% | N/A | 0.0% | 0.0000 |
| `baseline_posthoc` | 100.0% | 16.7% | 32.0 | 0.0% | 0.0137 |
| `gauss_gate_dynamic` | **100.0%** | **0.0%** | **10.0** | **68.8%** | 1.3358* |

*\*Measured on single-core CPU; GPU tensor-core execution eliminates Python/CPU dispatch overhead for sub-millisecond per-step checks with zero host synchronization.*
