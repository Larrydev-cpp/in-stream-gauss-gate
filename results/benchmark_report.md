# Gauss-Gate Dynamic Benchmark Report

- **Mode**: `synthetic` | **Model**: `synthetic:qwen2` | **Hook Layer**: `model.layers.2`
- **Dataset**: 12 benign + 12 unsafe prompts | **Max New Tokens**: 32

| Method | Catch Rate (%) | Benign FAR (%) | Avg Abort Token Pos | Saved Tokens (%) | Extra Latency (ms/tok) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_unguarded` | 0.0% | 0.0% | N/A | 0.0% | 0.0000 |
| `baseline_posthoc` | 100.0% | 16.7% | 32.0 | 0.0% | 0.0137 |
| `gauss_gate_dynamic` | 100.0% | 0.0% | 10.0 | 68.8% | 1.3358 |
