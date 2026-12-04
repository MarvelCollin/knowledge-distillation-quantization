# Measured size, memory and speed, general-base distilled student (Qwen2.5-1.5B)

`scripts/efficiency_table.py`, vLLM 0.33.0, one NVIDIA GeForce RTX 3090, 2026-12-03. Each speed is the
median of three timed runs after a warmup (temperature 0.6, top-p 0.95, seed 1234, 512 output tokens
per request with end-of-sequence ignored). Weight memory is the model-loading figure vLLM reports.
The 8- and 4-bit checkpoints are the real-kernel checkpoints (llmcompressor W8A16 per channel and
W4A16 group 128), served with vLLM's Marlin kernel.

| Checkpoint | On disk | Weights in GPU memory | Batch 1, tok/s | Batch 24, per request, tok/s | Batch 24, aggregate, tok/s |
|---|---|---|---|---|---|
| bf16 | 2.88 GiB | 2.91 GiB | 198.5 | 158.3 | 3,799 |
| W8A16 per channel | 1.66 GiB | 1.69 GiB | 282.7 | 212.6 | 5,102 |
| W4A16 group 128 | 1.06 GiB | 1.10 GiB | 363.7 | 233.2 | 5,596 |

Batch 24: 24 prompts, 12,288 output tokens, medians 3.23 s (bf16), 2.41 s (W8), 2.20 s (W4).
Batch 1: medians 2.58 s, 1.81 s, 1.41 s.
