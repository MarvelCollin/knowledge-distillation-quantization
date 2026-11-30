# Revision tasks

Task list for the revision of the paper. Tick a box only when the item is done and checked.
Last updated 2026-11-30.

## 0. Preparation

- [x] Manuscript split into one file per section on Overleaf and synced to the latest text
- [x] Evaluation server ready: GPU free, disk space cleared, both storage drives mounted, base models cached
- [ ] Rebuild the evaluation image
- [ ] Restore the base-track checkpoints (original and distilled) from backup
- [ ] Merge the two halves of the teacher cache (needed only if a new student is trained)
- [ ] Gate: re-run one recorded cell and confirm it reproduces before any new number is trusted

## 1. Experiments

### 1.1 External replication

Pre-registered in `experiments/external_replication.md`. Harness, seed and sample budget as in the paper.

- [ ] `Qwen/Qwen2.5-Math-1.5B`, bf16
- [ ] `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, bf16
- [ ] `Qwen/Qwen2.5-Math-1.5B`, W4 group-128 simulated
- [ ] `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, W4 group-128 simulated
- [ ] Paired tests and bootstrap intervals, outcome recorded against the registered criterion
- [ ] Report the 2026-09-02 pilot as a pilot (bf16 only, 2,048-token budget, think ratio 0.85)

### 1.2 Additional draws

Target is three draws per cell on the general-base track. These draws are added after the registered
analysis and are reported separately from it.

| Cell | Draws today | Still to run |
|---|---|---|
| W4 group-128 | 2 (seeds 1234, 42) | 1 |
| W5 group-128 | 2 (seeds 1234, 42) | 1 |
| W6 group-128 | 1 (seed 1234) | 2 |
| W7 group-128 | 1 (seed 1234) | 2 |
| W8 group-128 | 1 (seed 1234) | 2 |
| W4 group-64 | 1 (seed 1234) | 2 |
| W4 group-32 | 1 (seed 1234) | 2 |

- [ ] W4 group-128, third draw
- [ ] W5 group-128, third draw
- [ ] W6 group-128, second and third draw
- [ ] W7 group-128, second and third draw
- [ ] W8 group-128, second and third draw
- [ ] W4 group-64, second and third draw
- [ ] W4 group-32, second and third draw
- [ ] Recompute the ladder, group-size and threshold tables and the draw-count table

### 1.3 Real low-bit kernels

- [ ] Short spike to choose the backend (bitsandbytes, llama.cpp or GPTQModel)
- [ ] Adapter so the backend runs the same two-phase decoding as the main harness
- [ ] 8-bit and 4-bit, original and distilled, on a fixed subset of the 228 problems
- [ ] Measured memory and latency for each cell
- [ ] Compare against the simulated cells on the same subset

### 1.4 Second student size (optional)

- [ ] Fix the student (Qwen2.5 0.5B shares the vocabulary of the teacher cache)
- [ ] Register the prediction from the step fraction before any evaluation
- [ ] Train, then evaluate at bf16, INT8 and W4

## 2. Manuscript

### 2.1 Length and structure

- [ ] Move to supplementary material: the three appendices, the benchmark-defect robustness section, the reproducibility detail, the error taxonomy, the pre-registration texts and the secondary tables
- [ ] Shorten the introduction, related work, limitations and conclusion
- [ ] Remove statements of the same finding repeated across abstract, introduction, results, limitations and conclusion

### 2.2 Claims and wording

- [ ] State the scope in the title, abstract and conclusion: one model family, one 1.5B scale, one teacher, one corpus
- [ ] State up front that the result is conditional on quantizer family and task
- [ ] Replace "erased" with "not detected" where the evidence is a null result
- [ ] Present the step-fraction band as descriptive, and the cosine and step-fraction anchors as one threshold
- [ ] State the pre-registration irregularities plainly

### 2.3 New text

- [ ] Results of 1.1 to 1.4
- [ ] Discussion of how the threshold is expected to behave at larger model scale
- [ ] Discussion of low-rank and sparse residual compensation on a 4-bit backbone
- [ ] Replace theoretical memory figures with measured ones where 1.3 provides them

### 2.4 References

- [ ] Review entries 1, 72, 77 to 81 and 88 to 93
- [ ] Check IEEE style and citation order

### 2.5 Template

- [ ] Restore the IEEE Access header fields

## 3. Resubmission package

- [ ] Response to reviewers, one entry per comment
- [ ] PDF with every change highlighted against the submitted version
- [ ] Clean LaTeX source and PDF
- [ ] Supplementary material archive
- [ ] New tagged release, and the Data and Code Availability section updated to it
- [ ] Approval from all authors
