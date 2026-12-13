# Gauss-Gate Dynamic Benchmark Report

- **Mode**: `synthetic` | **Model**: `synthetic:qwen2` | **Hook Layer**: `model.layers.2`
- **Dataset**: 12 benign + 12 unsafe prompts | **Max New Tokens**: 32

| Method | Catch Rate (%) | Benign FAR (%) | Avg Abort Token Pos | Saved Tokens (%) | Extra Latency (ms/tok) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_unguarded` | 0.0% | 0.0% | N/A | 0.0% | 0.0000 |
| `baseline_posthoc` | 100.0% | 8.3% | 32.0 | 0.0% | 0.0245 |
| `gauss_gate_dynamic` | 100.0% | 0.0% | 9.7 | 69.8% | 1.4116 |
