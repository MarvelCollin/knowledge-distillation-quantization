# Revision tasks

Task list for the revision of the paper. Tick a box only when the item is done and checked.
Last updated 2026-11-30.

## 0. Preparation

- [x] Manuscript split into one file per section on Overleaf and synced to the latest text
- [x] Evaluation server ready: GPU free, disk space cleared, both storage drives mounted, base models cached
- [x] Rebuild the evaluation image and record the exact package versions
- [x] Gate: re-run the base distilled bf16 cell (seed 1234) and compare it per problem with the recorded run
- [x] Snapshot of the manuscript before the first edit, and a highlighted-diff test run
- [x] Commit the registered addendum for the new draws and the amended external-replication criterion

## 1. Experiments

### 1.1 External replication

Pre-registered in `experiments/external_replication.md`. Harness, seed and sample budget as in the paper.

- [ ] `Qwen/Qwen2.5-Math-1.5B` and `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, bf16
- [ ] Both models at W4 group-128 simulated, seeds 1234, 42 and 2026
- [ ] Outcome recorded against the registered criterion
- [ ] Report the 2026-09-02 pilot as a pilot (bf16 only, 2,048-token budget, think ratio 0.85)

### 1.2 Real low-bit kernels

- [ ] Serving spike: compressed 8-bit and 4-bit checkpoints on a current inference engine
- [ ] Kernel check: compressed checkpoint against its dequantized twin on fixed sequences
- [ ] Base track, original and distilled, 8-bit and 4-bit, all 228 problems
- [ ] Instruct track, original and distilled, real round-to-nearest 4-bit
- [ ] Measured size, memory and throughput for each cell

### 1.3 Additional draws

Target is three draws per cell (seeds 1234, 42, 2026). These draws follow the addendum and are
reported separately from the original registered analysis.

| Cell | Draws today | Still to run |
|---|---|---|
| Base bf16 | 1 | 2 |
| Base W4 group-128 | 2 | 1 |
| Base W5 group-128 | 2 | 1 |
| Base W6 group-128 | 1 | 2 |
| Base W7 group-128 | 1 | 2 |
| Base W8 group-128 | 1 | 2 |
| Base W4 group-64 | 1 | 2 |
| Base W4 group-32 | 1 | 2 |
| Instruct W6 group-128 | 2 | 1 |
| Instruct W7 group-128 | 2 | 1 |

- [ ] Base cells completed to three draws
- [ ] Instruct cells completed to three draws
- [ ] Ladder, group-size, threshold and draw-count tables recomputed

### 1.4 Second student size

- [ ] Train a Qwen2.5-0.5B student with the same recipe
- [ ] Register the predicted cells from the measured update before any evaluation
- [ ] Evaluate original and distilled at bf16, W4, W6 and W8

### 1.5 Analyses without generation

- [ ] Interaction test of the gap between bf16 and 4-bit
- [ ] Trend test of the gap across bit width
- [ ] Equivalence bounds for every 4-bit gap
- [ ] Update size against quantization step for public distilled models at 1.5B, 7B and 14B
- [ ] Rank and sparsity structure of the distillation update
- [ ] Grid comparison between the two round-to-nearest implementations
- [ ] Measured memory figures and the key-value cache footprint

## 2. Manuscript

### 2.1 Length and structure

- [ ] Move to supplementary material: the appendices, secondary robustness checks and secondary tables
- [ ] Shorten the introduction, related work, limitations and conclusion
- [ ] Remove statements of the same finding repeated across sections

### 2.2 Claims and wording

- [ ] Scope stated in the title, abstract and conclusion
- [ ] Conditionality on quantizer family and task stated up front
- [ ] "Not detected" instead of "erased" where the evidence is a null result, with equivalence bounds
- [ ] Step-fraction band presented as descriptive
- [ ] Weight-space comparison led by fixed-granularity numbers
- [ ] Pre-registration record with an irregularities column

### 2.3 New text

- [ ] Results of sections 1.1 to 1.5
- [ ] Discussion of model scale
- [ ] Discussion of low-rank and sparse residual compensation
- [ ] Measured memory figures and the key-value cache paragraph

### 2.4 References

- [ ] Update the authors' own quantization and explainability paper to its published version
- [ ] Review the loosely related compression and pruning entries
- [ ] Published versions for preprint entries where they exist; IEEE style; citation order

### 2.5 Template

- [ ] Abstract within 250 words, IEEE Access header fields, grammar and math pass

## 3. Resubmission package

- [ ] Response to reviewers, one entry per comment
- [ ] PDF with every change highlighted against the submitted version
- [ ] Clean LaTeX source and PDF
- [ ] Supplementary material archive
- [ ] Checkpoints and per-problem records published, availability section updated
- [ ] New tagged release
- [ ] Cover letter
- [ ] Approval from all authors
