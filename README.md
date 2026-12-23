# Reasoning for Competitive Programming

Code, registrations and measurements for the paper *"Reasoning for Competitive Programming:
Knowledge Distillation and Post-Training Quantization of Large Language Models in a 1.5B Model
Family."*

The study distills a DeepSeek-R1-Distill-Qwen-7B teacher into 1.5B Qwen2.5 students on
unit-test-verified LeetCode traces, then asks whether the distillation gain survives post-training
quantization. In this setting 8-bit weights preserve the gain. At 4 bits, round-to-nearest reduces it
for students trained with bfloat16 master weights and not detectably for students trained with float32
master weights, and GPTQ in a current toolchain keeps the base-track gain and part of the instruct
gain. No weight-space quantity measured here predicts every outcome.

The files under `notes/`, `history/` and `experiments/` are dated working records. Their wording and
early conclusions are those of the time of writing; the paper states the final ones.

## What this repository contains

| Path | Contents |
|---|---|
| `src/distillation/` | Sparse top-k Skew-KLD loss, QEAD token weighting, quantization-aware distillation |
| `src/teacher/` | Teacher serving and top-k logit cache builder |
| `src/student/`, `src/data/` | Student model wrapper, dataset, batching, cache indexing |
| `src/evaluation/` | Generation and sandboxed unit-test execution harness |
| `scripts/` | Training, evaluation, quantization, and every measurement script behind the paper |
| `config/` | Run configurations (base track, general track, 3B, barebone) |
| `logs/` | Weight-space statistics, cosine transmission ladders, GPTQ transmission measurements |
| `notes/`, `history/`, `experiments/` | Pre-registrations, findings log, and method notes |

### Scripts behind specific results

| Script | Produces |
|---|---|
| `scripts/train.py` | Distillation training |
| `scripts/evaluate.py`, `scripts/compare_eval.py` | Held-out solve rates on the 228-problem split |
| `scripts/analyze_weight_quant.py` | Weight-space statistics (kurtosis, tail mass, NMSE, step fraction) |
| `scripts/cos_ladder.py` | Directional transmission of the update at each bit width |
| `scripts/probe_quant_grid.py` | The precision grid and the W4-to-W8 ladder |
| `scripts/quantize_real.py`, `scripts/quantize_int8.py`, `scripts/quantize_delta.py` | Real-toolchain quantization and split-precision reconstruction |
| `scripts/gptq_transmission.py`, `scripts/compare_quantizers.py` | Calibration-based quantizer comparison |
| `scripts/activation_probe.py` | Teacher-forced activation-space agreement |
| `scripts/significance_tests.py`, `scripts/tost_equivalence.py` | Paired significance and equivalence tests |
| `scripts/evalplus_reasoning_codegen.py`, `scripts/evalplus_significance.py` | HumanEval+ and MBPP+ generality check |
| `scripts/analyze_failures.py`, `scripts/make_figures.py` | Failure taxonomy and paper figures |

## Requirements

A CUDA GPU and Docker with the NVIDIA container runtime. The base models are public on Hugging
Face and need no access token. Python dependencies are pinned in `requirements.txt` (PyTorch,
Transformers, vLLM, EvalPlus).

## Running

```bash
cp .env.example .env          # all entries are optional
docker compose build

docker compose run --rm train                                  # distillation
docker compose run --rm evaluate                               # held-out evaluation
docker compose run --rm compare_eval                           # original vs distilled
```

`./menu.sh` wraps the same pipeline in an interactive menu covering cache building, training,
evaluation, the quantization grid, and the weight-space measurements.

Problem statements are not redistributed here. They are pulled from the
[LeetCodeDataset](https://arxiv.org/abs/2504.14655) release at runtime.

## Evaluation records

The per-problem evaluation records of the LeetCode cells are attached to the
[`v2.0-paper` release](https://github.com/MarvelCollin/knowledge-distillation-quantization/releases/tag/v2.0-paper)
as `evaluation_records.tar.gz`. Each JSON file is one evaluated configuration and holds, for each of
the 228 held-out problems, the five generated programs, the outcome of every test-case execution and
the solve flag. Test inputs and expected outputs are not included; they belong to the LeetCodeDataset
release. Files marked `[verified]` cover the 116-problem subset, and the two `rkspike` files are
8-problem load tests that no result uses. To rerun the interval analysis, extract the archive and point
`scripts/revision_analysis.py` at it.

## Available on request

These artifacts are too large to host here and are available from the corresponding author on request:

- The student checkpoints, roughly 3 GB each
- The verified teacher traces
- The sparse top-k teacher logit cache

The aggregate measurements (weight-space statistics, transmission ladders, quantizer comparisons and
bootstrap intervals) are under `logs/`.

## License

Code is released under the Apache License 2.0. Teacher traces derived from the LeetCodeDataset
release follow the terms of that release.

## Citation

```bibtex
@article{collin2026reasoning,
  title   = {Reasoning for Competitive Programming: Knowledge Distillation and Post-Training
             Quantization of Large Language Models in a 1.5B Model Family},
  author  = {Collin, Marvel and Tjahyadi, Bertrand Geraldo and Sanjaya, Helena Aurelia
             and Suhartono, Derwin},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```
