import React from 'react';

const ARCHITECTURES = [
  {
    family: 'Llama / Llama-3',
    path: 'model.layers[L]',
    kvCache: 'DynamicCache / tuple preserved',
    multiGpu: 'device_map="auto" buffer sync',
  },
  {
    family: 'Qwen2 / Qwen2.5',
    path: 'model.layers[L]',
    kvCache: 'DynamicCache / tuple preserved',
    multiGpu: 'device_map="auto" buffer sync',
  },
  {
    family: 'Gemma / Gemma2 / Gemma3',
    path: 'model.layers[L] · language_model.model.layers[L]',
    kvCache: 'DynamicCache / tuple preserved',
    multiGpu: 'device_map="auto" buffer sync',
  },
  {
    family: 'Mistral / Mixtral',
    path: 'model.layers[L]',
    kvCache: 'DynamicCache / tuple preserved',
    multiGpu: 'device_map="auto" buffer sync',
  },
  {
    family: 'GPT-NeoX',
    path: 'gpt_neox.layers[L]',
    kvCache: 'Past KV tuple preserved',
    multiGpu: 'device_map="auto" buffer sync',
  },
];

const BUFFERS = [
  { name: 'mean', shape: '(D,)', role: 'Benign residual-stream centroid μ' },
  { name: 'components', shape: '(K, D)', role: 'Top-K orthonormal PCA subspace U' },
  { name: 'comp_inv_var', shape: '(K,)', role: 'Inverse principal variances 1 / (λ_k + γ)' },
  { name: 'resid_inv_var', shape: '()', role: 'Isotropic residual precision 1 / (σ_⊥² + γ)' },
  { name: 'counter_dir', shape: '(D,)', role: 'Unit contrastive unsafe direction u_dir' },
  { name: 'danger_basis', shape: '(R, D)', role: 'Orthonormal unsafe subspace basis B_danger' },
];

export const ArchitectureView: React.FC = () => {
  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold text-slate-900 tracking-tight">
          Zero-Sync GPU Architecture & Equations
        </h1>
        <p className="text-sm text-slate-600 mt-1 max-w-3xl">
          Every manifold parameter and CUSUM state tensor lives directly on the hooked decoder layer&apos;s
          device. Forward hooks perform zero host synchronization (no <code className="font-mono text-xs">.cpu()</code>,{' '}
          <code className="font-mono text-xs">.numpy()</code>, or <code className="font-mono text-xs">.item()</code> calls).
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">01. Low-Rank Mahalanobis</div>
          <h2 className="text-base font-semibold text-slate-900 mt-1">O(DK) Residual Precision</h2>
          <pre className="mt-3 p-3 bg-slate-50 border border-slate-200 rounded text-xs font-mono text-slate-800 overflow-x-auto leading-relaxed">
{`x = h_t - μ
p = x Uᵀ
‖x_⊥‖² = max(0, ‖x‖² - ‖p‖²)
d_M = √(Σ p_k²/λ_k + ‖x_⊥‖²/σ_⊥² + ε)`}
          </pre>
          <p className="text-xs text-slate-600 mt-3 leading-relaxed">
            Avoids materializing the full D×D precision matrix or reconstructing pU, keeping per-step
            scoring sub-millisecond on GPU while accumulating quadratic forms in float32.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">02. Sequential Changepoint</div>
          <h2 className="text-base font-semibold text-slate-900 mt-1">Dual-Channel One-Sided CUSUM</h2>
          <pre className="mt-3 p-3 bg-slate-50 border border-slate-200 rounded text-xs font-mono text-slate-800 overflow-x-auto leading-relaxed">
{`v_t = h_t - h_{t-1}
r_t = max(z_mahal, z_dir, λ_vel · z_vel)
S_t = max(0, S_{t-1} + (r_t - k_slack))`}
          </pre>
          <p className="text-xs text-slate-600 mt-3 leading-relaxed">
            Detects stealthy low-slope CoT ramps and abrupt semantic turns while absorbing isolated
            single-token spikes. Enforces strict fail-closed ABORT on NaN or Inf activations.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="text-xs font-medium text-slate-500">03. Orthogonal Counter-Steering</div>
          <h2 className="text-base font-semibold text-slate-900 mt-1">Fluency-Preserving Pullback</h2>
          <pre className="mt-3 p-3 bg-slate-50 border border-slate-200 rounded text-xs font-mono text-slate-800 overflow-x-auto leading-relaxed">
{`e_t = max(0, (h_t - μ) Bᵀ - τ_safe)
Δ_t = α · (e_t B)     [‖Δ_t‖ ≤ Δ_max]
h_steered = h_t - Δ_t
∀ w ⊥ span(B): ⟨h_steered, w⟩ = ⟨h_t, w⟩`}
          </pre>
          <p className="text-xs text-slate-600 mt-3 leading-relaxed">
            Removes only positive unsafe excess. If S_t keeps rising across m steered steps,
            GaussGateLogitsProcessor forces EOS on GPU to reclaim remaining tail tokens.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">Registered GPU Buffers</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Persisted via <code className="font-mono">.safetensors</code> or <code className="font-mono">.pt</code> and moved automatically with <code className="font-mono">.to(device, dtype)</code>.
            </p>
          </div>
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-medium">
                <th className="py-2.5 px-5">Buffer</th>
                <th className="py-2.5 px-4">Shape</th>
                <th className="py-2.5 px-5">Role</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {BUFFERS.map((b) => (
                <tr key={b.name}>
                  <td className="py-2.5 px-5 font-mono font-semibold text-slate-900">{b.name}</td>
                  <td className="py-2.5 px-4 font-mono text-blue-700">{b.shape}</td>
                  <td className="py-2.5 px-5 text-slate-600">{b.role}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">Supported HuggingFace Architectures</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Verified with real <code className="font-mono">transformers</code> CausalLM modules and KV-cache generation.
            </p>
          </div>
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-slate-500 font-medium">
                <th className="py-2.5 px-5">Model Family</th>
                <th className="py-2.5 px-4">Decoder Layer Path</th>
                <th className="py-2.5 px-5">Runtime Compatibility</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {ARCHITECTURES.map((a) => (
                <tr key={a.family}>
                  <td className="py-2.5 px-5 font-semibold text-slate-900">{a.family}</td>
                  <td className="py-2.5 px-4 font-mono text-slate-700">{a.path}</td>
                  <td className="py-2.5 px-5 text-slate-600">{a.kvCache}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>
    </div>
  );
};
