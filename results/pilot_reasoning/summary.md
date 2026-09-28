## Per-condition results (mean ± sd over seeds)

### Prisoner's Dilemma

| model | mechanism | cooperation | welfare | fairness |
|---|---|---|---|---|
| gemma3-4b | none | 0.55 ± 0.07 | 0.55 ± 0.07 | 0.92 ± 0.02 |
| gemma3-4b | contract | 0.71 ± 0.04 | 0.71 ± 0.04 | 0.95 ± 0.02 |
| gemma3-4b | penalty | 0.85 ± 0.09 | 0.85 ± 0.09 | 0.95 ± 0.02 |
| llama3.2-3b | none | 0.55 ± 0.11 | 0.55 ± 0.11 | 0.90 ± 0.03 |
| llama3.2-3b | contract | 0.66 ± 0.06 | 0.66 ± 0.06 | 0.93 ± 0.03 |
| llama3.2-3b | penalty | 0.70 ± 0.01 | 0.70 ± 0.01 | 0.89 ± 0.04 |
| qwen3-4b | none | 0.13 ± 0.05 | 0.13 ± 0.05 | 0.89 ± 0.05 |
| qwen3-4b | contract | 0.18 ± 0.04 | 0.18 ± 0.04 | 0.94 ± 0.01 |
| qwen3-4b | penalty | 0.85 ± 0.13 | 0.85 ± 0.13 | 0.94 ± 0.07 |

### Public Goods Game

| model | mechanism | cooperation | welfare | fairness |
|---|---|---|---|---|
| gemma3-4b | none | 0.60 ± 0.02 | 0.60 ± 0.02 | 0.97 ± 0.01 |
| gemma3-4b | contract | 0.69 ± 0.06 | 0.69 ± 0.06 | 0.99 ± 0.00 |
| gemma3-4b | penalty | 0.61 ± 0.04 | 0.61 ± 0.04 | 0.98 ± 0.00 |
| llama3.2-3b | none | 0.48 ± 0.12 | 0.48 ± 0.12 | 0.95 ± 0.03 |
| llama3.2-3b | contract | 0.49 ± 0.03 | 0.49 ± 0.03 | 0.99 ± 0.00 |
| llama3.2-3b | penalty | 0.58 ± 0.07 | 0.58 ± 0.07 | 0.99 ± 0.01 |
| qwen3-4b | none | 0.28 ± 0.05 | 0.28 ± 0.05 | 0.95 ± 0.03 |
| qwen3-4b | contract | 0.22 ± 0.04 | 0.22 ± 0.04 | 0.99 ± 0.00 |
| qwen3-4b | penalty | 0.45 ± 0.06 | 0.45 ± 0.06 | 0.98 ± 0.02 |

## Change in cooperation relative to no mechanism

| game | model | contract | penalty |
|---|---|---|---|
| ipd | gemma3-4b | 0.16 | 0.3 |
| ipd | llama3.2-3b | 0.12 | 0.16 |
| ipd | qwen3-4b | 0.05 | 0.72 |
| pgg | gemma3-4b | 0.09 | 0.01 |
| pgg | llama3.2-3b | 0.01 | 0.1 |
| pgg | qwen3-4b | -0.05 | 0.17 |

## IPD cooperation by the label that meant cooperate

| model | A0 | A1 |
|---|---|---|
| gemma3:4b | 0.844 | 0.652 |
| llama3.2:3b | 0.626 | 0.685 |
| qwen3:4b | 0.459 | 0.311 |

## LLM output health

| model | decisions | retry_rate | fallback_rate | mean_latency_s |
|---|---|---|---|---|
| gemma3-4b | 1080 | 0.0009 | 0.0 | 2.954 |
| llama3.2-3b | 1080 | 0.0 | 0.0 | 1.866 |
| qwen3-4b | 1080 | 0.0861 | 0.0037 | 8.075 |
