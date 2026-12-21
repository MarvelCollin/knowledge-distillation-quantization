# Registered addendum: revision experiments

Registered 2026-11-30, before any new draw listed below was run. The commit that adds this file is
the registration timestamp.

Existing draws were known when this was written, including that the W5 test-rate interval excludes
zero on both existing draws. Only the new draws are prospective. Every label below is also computed
on the new draws alone, as a sensitivity analysis.

## Why this addendum exists

Reviewers of the first submission asked for (a) at least three draws in the transition region of the
precision ladder and in the group-size control, (b) the external replication of
`experiments/external_replication.md`, and (c) a check with real low-bit kernels. This addendum fixes,
in advance, which new cells are run and how they are analysed.

It does not change any earlier registration or its recorded verdict. The W5 cell of the dose-response
remains "not replicated under the registered rule", and the instruct-track crossover remains
"not confirmed". The one-bit cross-track offset stays "suggestive" whatever labels the instruct cells
receive below. Everything here is reported as analysis added at revision time, separately from the
original registered analyses.

## What a draw is

A draw is one evaluation of a fixed checkpoint with one decoding seed. Training seeds are not varied.
The general-base track uses the seed-7 training checkpoint throughout, as in the paper. Intervals
therefore cover problems and decoding randomness, not training randomness.

## Seeds and draw count

Decoding seeds: 1234, 42, 2026. Every cell listed below ends with exactly three draws, one per seed.
Existing draws at seeds 1234 and 42 are reused. No fourth draw is added to any cell.

An earlier public task list named 7 as the third seed. It was changed to 2026 before any draw at
either value existed, to avoid confusion with the training seed.

## Cells

General-base track, original and distilled arm in every cell, simulated weight-only quantization with
`scripts/quantize_int8.py`, grid-checked with `scripts/probe_quant_grid.py` before evaluation:

| Cell | Existing seeds | New seeds |
|---|---|---|
| bf16 | 1234 | 42, 2026 |
| W4 group-128 | 1234, 42 | 2026 |
| W5 group-128 | 1234, 42 | 2026 |
| W6 group-128 | 1234 | 42, 2026 |
| W7 group-128 | 1234 | 42, 2026 |
| W8 group-128 | 1234 | 42, 2026 |
| W4 group-64 | 1234 | 42, 2026 |
| W4 group-32 | 1234 | 42, 2026 |

Instruct track, original and distilled arm, group-128: W6 and W7 at seed 2026.

No other cell of these two tracks is run under this addendum.

## Harness and engine

Unchanged from the paper: 228 held-out problems, 5 samples per problem, temperature 0.6, top-p 0.95,
30,720 new tokens, think ratio 0.5, repetition penalty 1.05 in the code phase, sandboxed execution.

Engine scheduling settings change for the new draws: 76 prompts per call (`EVAL_CHUNK_SIZE=76`),
48 concurrent sequences (`EVAL_MAX_NUM_SEQS=48`), and synchronous output processing
(`--sync-output`) for every new draw. Per-request seeds are the decoding seed plus the sample index,
so these settings change scheduling, not sampling parameters or seeds. Each result file records the
values used (`engine_chunk_size`, `engine_max_num_seqs`, `sync_output`). Both arms of a draw share
the same image and settings.

Gate before any governed draw: the general-base distilled bf16 cell at seed 1234 is re-run with the
new settings, under a fresh label so that no stored record is reused, and compared with the recorded
run. Its result file must show the new settings. Pass: solved count within 2 of the record, test rate
within 3 points, exact McNemar p > 0.05. On failure the original settings (24 prompts per call, 16
concurrent sequences) are gated the same way, with `--sync-output`; if that passes, every new draw
uses them. If that also fails, no governed draw runs until a dated entry in the deviation log below
records the cause. The gate run is never used as a draw.

## Records

Only complete records (228 problems, 5 samples each) are read. A crashed run is resumed from its saved
generations or re-run, at the same seed and settings; no run is repeated because of its results.
Nothing is excluded; truncated outputs are scored as produced.

## Analysis, fixed now

Primary metric: test-case pass rate as in the paper. For each arm and problem it uses the first
sample: passed tests summed over problems, divided by total tests. Per-problem passed counts are
averaged over the three draws before pooling.

Gap: distilled minus original test-case rate, in percentage points.

Interval: paired bootstrap over the 228 problems, 20,000 resamples, percentile 95% interval,
random seed 12345. Each resample draws 228 problems with replacement and recomputes the pooled ratio.
The same resampled problem indices are used for every cell, so joint quantities are computed per
resample. Intervals are not adjusted for multiplicity. Implementation: `scripts/revision_analysis.py`
as committed with this file; any later change to it is entered in the deviation log. Its self-check
reproduces the published single-draw ladder intervals; for the W5 seed-42 cell it gives
[+6.1, +12.5] where the first submission printed [+5.2, +13.4], with the point estimate unchanged.
Both intervals lie above zero, and the source of the printed value was not recovered.

The solved-count verdict applies the same labels and resampling to the per-problem solved flag (any
of five samples), averaged over the draws, as a difference in problems.

Labels:

- "present": the interval lies above zero.
- "reversed": the interval lies below zero.
- "not detected": the interval contains zero.

Bracket over the group-128 ladder W4 to W8: the lower edge is the highest width at and below which no
cell is "present"; the upper edge is the lowest width at and above which every cell is "present".
If a "present" cell is followed by a cell that is not "present" at a higher width, the pattern is
reported as non-monotone and no bracket is given. No single-bit crossover is claimed.

Secondary, reported beside the primary: solved count per draw; pass@1 and pass@5 per problem pooled
over the 15 samples of the three draws with the unbiased estimator; test-case rate over all five
samples; per-draw exact McNemar tests, in the supplementary material only and never combined by
counting.

Interaction, general-base track only: the three-draw bf16 gap minus the three-draw gap of each
quantized cell, resampled jointly. "Reduced" if the interval lies above zero, otherwise "not
distinguishable from the bf16 gain".

Trend: the least-squares slope of the five group-128 gaps (W4 to W8) on bit width, in points per bit,
resampled jointly.

Retention bound, for W4 group-128, group-64 and group-32: the 95th bootstrap percentile of
(cell gap - 0.5 x bf16 gap), resampled jointly, and the smallest fraction f of the bf16 gap whose
bound lies below zero. Below zero at 0.5: "not detected; under half the bf16 gain". Otherwise:
"not detected; half the bf16 gain not excluded". The 0.5 margin follows the 50% effect-retention
convention of non-inferiority trials and was set knowing the two existing W4 draws; f is the primary
report. The retention label is used only for a cell labelled "not detected"; the bound and f are
reported for all three. No cell is described as "equivalent".

A "present" label at W4 group-64 or group-32 is reported as contradicting the group-size prediction.

## Amendment to `experiments/external_replication.md`

1. Criterion metric. The registration names test-case pass rate as primary; the criterion is applied
   to it, with "excludes zero" read as "lies above zero". The gain is declared present at W4 if the
   interval of the test-rate gap, averaged over the three W4 draws, lies above zero, and absent if it
   contains zero or lies below zero while the bf16 interval lies above zero. If the bf16 interval contains zero, the
   experiment is uninformative. The solved-count verdict is reported beside it; if the two differ,
   both are stated wherever the result is cited. No floor-effect exemption is applied.
2. Draws. The W4 pair runs at seeds 1234, 42 and 2026 from the start. This replaces the registration's
   "Draw discipline" section in full; no W4 cell of this experiment existed when this was written.
   The bf16 pair is one draw at seed 1234: its role is only to establish that a gain exists before
   quantization.
3. Pilot disclosure. A bf16-only pilot of this experiment ran on 2026-09-02 at decoding seed 1234
   with a 2,048-token budget and a think ratio of 0.85, not the paper harness. Its first output was
   written at 05:33:59 UTC, 19 minutes 47 seconds after the registration commit at 05:14:12 UTC. It
   cannot be shown that the pilot started after the registration commit. It solved 35 of 228 problems
   with test-case rate 15.0% for Qwen/Qwen2.5-Math-1.5B and 64 of 228 with 31.1% for
   deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B. Its bf16 outcome was known when this amendment was
   written, and it was not reported in the first submission. No W4 cell of this experiment had been
   run. The pilot is reported as a pilot and is not part of the registered result.
4. The prediction and the pre-declared falsification clause are unchanged.

## Real low-bit kernels

Descriptive, with no success criterion. Checkpoints are written by llm-compressor as round-to-nearest
weight-only checkpoints in compressed form (8-bit per output channel; 4-bit with group size 128) and
served by a current vLLM release that loads them natively; the engine version is recorded in each
result. One draw at seed 1234 on all 228 problems: the general-base original and distilled arms at
8 and 4 bits, the instruct original and distilled arms at 4 bits, and a bf16 distilled control under
the same engine. A compressed checkpoint is also compared with its dequantized twin on the 100 fixed
sequences of `scripts/activation_probe.py`.

If no engine loads the compressed checkpoints, the fallback is llama.cpp with Q8_0 and Q4_K_M
weights on the 76 problems whose index is divisible by 3, reported as a different quantizer.

Deployment statements cite the real-kernel cells whether or not they agree with simulation.
Simulation remains the only instrument for configurations no kernel supports (W5 to W7, the
group-size axis).

## Scope of what is registered

Any analysis not listed here is labelled post hoc wherever it is reported.

## Deviation log

Append-only. Each entry is dated and written before the affected result is read.

### 2026-11-30. External replication, forced change of decoding budget

Qwen/Qwen2.5-Math-1.5B has a 4,096-token context (max_position_embeddings 4096), so the paper
harness cannot run on it: the engine refuses a 32,768-token context. The harness reserves 2,048
tokens for the prompt, which leaves at most 2,048 new tokens. Every cell of the external replication,
both arms, therefore uses 2,048 new tokens. Nothing else changes: the think ratio stays 0.5 as in the
paper, and seeds, draws, engine settings, metric, criterion, analysis and falsification clause are as
registered.

The 2026-09-02 pilot also used 2,048 new tokens, consistent with this limit, with a think ratio of
0.85; its records do not state the reason. That ratio is not adopted, because the context limit
forces only the budget and the pilot's bf16 outcome at 0.85 is known. The limit was not carried into
the registration or this addendum, which is why both name the paper harness.

The result holds for a 2,048-token budget only and is not in the units of the paper's 30,720-token
cells. Truncation counts are reported for every cell; truncation is no ground for an exemption. If the
bf16 gain is not detected at this budget, the outcome is "uninformative".

When the queue first reached this experiment, the bf16 cell failed twice at model load for this
reason, with no generation for either model. The queue then wrote and grid-checked both W4
checkpoints and started the seed-1234 W4 cell, which was stopped after loading the problem list and
before loading any model. No generation and no result file of this experiment exists apart from the
disclosed pilot. From here on the queue halts this experiment on any cell failure.

### 2026-11-30. General-base bf16 cell at seed 42 rerun after an infrastructure failure

The first run of this cell finished the original arm and then stopped before loading the distilled
arm. The launcher of the external replication waited for free GPU memory, saw it in the pause between
the two arms of this cell and started its own first cell, so the distilled arm found 1.8 GB free and
stopped with no generation. The cell is rerun in full, both arms, with the registered settings, after
the first pass of the queue. The original-arm record of the failed run is overwritten; its result was
not read. The external replication cells ran alone on the GPU and are unaffected.

### 2026-11-30. Real-kernel software environment

vLLM 0.33.0 pins compressed-tensors 0.17.0, and no llm-compressor release supports that version
together with the torch and transformers versions of that engine. The compressed checkpoints are
therefore written in a separate environment of the same image (llm-compressor 0.12.0.3 with
compressed-tensors 0.17.1, on the CPU) and served by vLLM 0.33.0 (torch 2.14.0, transformers 5.20.2,
Python 3.12). The simulated cells ran on vLLM 0.6.6.post1 under Python 3.10, so engine, libraries and
interpreter all differ. Real-kernel cells are compared with each other and with the bf16 distilled
control under the new engine; any comparison with a simulated cell names the engine change. The exact
package versions are in the image's freeze files.

### 2026-11-30. Server restart during the queue

The server restarted at about 07:17 UTC while the general-base cell at W4 group 128, seed 2026, was
running (started 07:13 UTC). The cell is rerun in full when the restarted queue reaches it; the partial
output of the interrupted run is overwritten and was not read. Cells completed before the restart are
unaffected.

### 2026-11-30. Correction to the entry on the bf16 seed-42 rerun

The rerun did not repeat the original arm. The evaluator reuses an arm whose record is complete and
whose settings are unchanged, and the original-arm record of the first run (written 04:15:55 UTC, all
228 problems with five samples, registered settings) was complete before the distilled arm failed, so
only the distilled arm was generated again. The earlier statement that both arms are rerun and the
original-arm record overwritten is wrong. The reused record had not been read when this correction was
written. The interrupted W4 group-128 seed-2026 cell had no complete arm record at the restart, so
both of its arms are generated again.

### 2026-12-01. Real low-bit kernels: 8-bit granularity, quantizer grid, bf16 control, engine process

Written before any real-kernel cell produced a result.

8-bit granularity. The section above registers 8-bit checkpoints per output channel, the granularity
of the paper's simulated 8-bit cells. In compressed-tensors 0.17.1 the W8A16 preset of llm-compressor
is group-128, so the first 8-bit checkpoints were written at group 128. They were compared with the
simulated quantizer on the CPU only and never evaluated. They are replaced by checkpoints written with
an explicit symmetric per-output-channel scheme, as registered (commit `db22785`). The real 8-bit cell
is compared with the paper's simulated per-channel 8-bit cell.

Quantizer grid. Both quantizers are symmetric round-to-nearest with the scale taken from the absolute
maximum of each group or channel. At 4 bits the llm-compressor scale is 0.933 times the simulated one
(the maximum divided by 7.5 instead of 7) and uses all 16 codes from -8 to 7, where
`scripts/quantize_int8.py` uses 15 codes from -7 to 7. At 8 bits the scales differ by about 0.3%.
Measured on the general-base checkpoints with `scripts/compare_quant_grids.py`
(`logs/quant_grids_*.json`), as error relative to the bf16 weights:

| Precision | Real error | Simulated error | Weights identical |
|---|---|---|---|
| 4 bits, group 128 | 0.118 | 0.125 | 17% |
| 8 bits, per channel | 0.0104 | 0.0101 | 49% |

Real-kernel cells therefore differ from simulated cells in the quantizer grid as well as in the
engine. Comparing each compressed checkpoint with its dequantized bf16 twin separates kernel error from
the grid.

bf16 control. The control runs both arms, original and distilled, instead of the distilled arm alone,
so that the bf16 gap and the real-kernel gaps are measured under one engine. This adds an arm and
removes nothing.

Engine process. vLLM 0.33.0 runs its engine core in a separate process. The evaluator reads GPU memory
before it loads a model, which initialises CUDA, so that process is spawned instead of forked
(`VLLM_WORKER_MULTIPROC_METHOD=spawn`, set for the real-kernel image only). The first load test failed
at model load for this reason, before any generation. Two engine arguments that vLLM 0.33.0 no longer
accepts (`swap_space`, `disable_async_output_proc`) are passed only to engines that accept them
(commit `878c968`), so the simulated cells run as before. In real-kernel records `sync_output`
therefore states the requested setting only.

### 2026-12-01. Real-kernel sampler

Written before any real-kernel cell produced a result. The second load test loaded the 4-bit
compressed checkpoint on the Marlin kernel and then stopped before any generation: vLLM 0.33.0 picks
FlashInfer for top-p and top-k sampling, which must be compiled on first use, and the image has no CUDA
compiler. Real-kernel runs therefore use vLLM's PyTorch top-p and top-k sampler
(`VLLM_USE_FLASHINFER_SAMPLER=0`, set for the real-kernel image only). Sampling parameters and
per-request seeds are unchanged; the random streams differ from those of vLLM 0.6.6 in any case.

### 2026-12-01. Post hoc diagnostics for the real-kernel cells

Written after the twin comparison and the real 4-bit general-base cell were read, before any result
of the two diagnostics below exists. Both are post hoc and are labelled so wherever they are reported.

The real 4-bit cell (one draw, seed 1234) gave test-case rates of 7.32 (original) and 7.13
(distilled), a gap of -0.19 points; the three simulated 4-bit group-128 draws gave 7.48 to 8.14 and
4.30 to 4.81. The real cell differs from the simulated ones in the quantizer grid and in the engine,
so two diagnostics are added.

1. Engine noise floor. The bf16 distilled checkpoint is passed through `scripts/activation_probe.py`
   under vLLM 0.6.6 and compared with the same checkpoint under vLLM 0.33.0, as a reference size for
   the twin comparison.
2. Grid under the old engine. The dequantized bf16 twins of both real 4-bit checkpoints (original and
   distilled) are evaluated under vLLM 0.6.6 with the settings of the simulated cells, one draw at
   seed 1234. Against the simulated 4-bit group-128 cell this changes only the quantizer grid; against
   the real 4-bit cell it changes the engine and the kernel.

The real-kernel cells and their registered reading are unchanged.

### 2026-12-01. Further draws of the real-kernel general-base cells

Written after the real 8-bit cell and the bf16 control under vLLM 0.33.0 were read, before any of the
draws below exists. Post hoc, labelled so wherever reported.

Under vLLM 0.33.0, one draw at seed 1234, the general-base gaps are +4.95 points at bf16 (original
14.23, distilled 19.18), +8.13 at 8 bits and -0.19 at 4 bits. The three bf16 draws under vLLM 0.6.6
gave +6.58 to +11.71. The evaluation prompts and their token ids are identical under both engines
(checked on all 228 problems for both models), so the difference is the engine or draw-to-draw
variation, which one draw cannot separate.

The three general-base real-kernel cells (bf16 control, 8 bits per channel, 4 bits group 128) are
therefore run at seeds 42 and 2026 as well, both arms, under vLLM 0.33.0 with the settings of the
seed-1234 draws. The three draws of each cell are analysed with `scripts/revision_analysis.py` and its
registered settings (paired bootstrap, 20,000 resamples, seed 12345), the bf16 control as reference, so
that each real-kernel gap and its difference from the bf16 gap carry an interval under one engine. The
instruct real-kernel cell stays at one draw, since it has no bf16 control under the new engine.
The analysis spec is `logs/revision_spec_realkernel.json`.

### 2026-12-01. Second student size: prediction rule

Written while the Qwen2.5-0.5B student was training (started 17:45 UTC), before its update was
measured and before any evaluation of it. The rule below fixes the predictions; a later entry applies
it to the measurement, before any evaluation cell of this student runs.

Student. Qwen/Qwen2.5-0.5B distilled with the general-base recipe and teacher cache, untuned, training
seed 7 (`config/config_general_05b.yaml`, which differs from `config/config_general.yaml` only in the
student and the output directory).

Measurement. `scripts/analyze_weight_quant.py` gives the update size `kd_delta_rel`
(`logs/weightstats_base05b.json`); `scripts/cos_ladder.py` gives `noise_rel` and `kd_cos` for 4 to 8
bits at group 128 (`logs/cos_ladder_base05b_g128.json`). The step fraction at b bits is
`kd_delta_rel / (sqrt(12) * noise_rel_b)`, as in `scripts/scale_weightstats.py`. On the 1.5B
general-base track this gives 2.03, 4.35, 8.98, 18.2 and 36.8% for 4 to 8 bits.

Rule. On the 1.5B tracks under this addendum, every cell with a step fraction of 4.35% or more is
"present" (general base 5 to 8 bits, instruct 6 and 7 bits) and no cell with 2.53% or less is
"present" (general base 4 bits at group 128, 64 and 32). For each quantized cell of the 0.5B student:

- step fraction 4.35% or more: predicted "present";
- step fraction 2.53% or less: predicted not "present" ("reversed" or "not detected");
- in between: no prediction, reported descriptively.

Cells. Original and distilled 0.5B at bf16 and at 4, 6 and 8 bits with group 128, simulated with
`scripts/quantize_int8.py` and grid-checked with `scripts/probe_quant_grid.py`, three draws at seeds
1234, 42 and 2026, with the harness and engine settings of the general-base draws above (vLLM 0.6.6,
76 prompts per call, 48 sequences, synchronous output).

Analysis. `scripts/revision_analysis.py` with its registered settings and
`logs/revision_spec_e4.json`: labels for every cell, bf16 as reference, interaction for the three
quantized cells, retention bound at 4 bits. The solved-count verdict is reported beside the test-rate
verdict. No floor-effect exemption is applied.

Scoring. A cell with a prediction is "confirmed" if its label matches and "contradicted" otherwise.
If the bf16 interval does not lie above zero, the experiment is uninformative and no prediction is
scored.

### 2026-12-01. Second student size: measured step fractions and predictions

Written after the measurement (20:47 UTC) and before any evaluation cell of the 0.5B student. Training
ran its three epochs (5,283 optimizer steps); the last-epoch checkpoint is evaluated, as on the 1.5B
track. The mean distillation loss was above zero in every epoch (0.081 in the last, with 28% of
batches carrying teacher top-k), so the student was distilled and not only fine-tuned.

The update is `kd_delta_rel` = 0.0143 (1.5B general base: 0.0089). At group 128
(`logs/weightstats_base05b.json`, `logs/cos_ladder_base05b_g128.json`):

| Bits | `noise_rel` | Step fraction | `kd_cos` | Prediction |
|---|---|---|---|---|
| 4 | 0.132 | 3.13% | 0.236 | none (between 2.53% and 4.35%) |
| 6 | 0.0300 | 13.8% | 0.515 | "present" |
| 8 | 0.0073 | 56.6% | 0.874 | "present" |

Five and seven bits were measured (6.69% and 28.1%) and are not evaluated.

The 4-bit cell falls between the two edges of the rule, carries no prediction and is reported
descriptively. Only the 6- and 8-bit predictions are scored. Both lie far above the upper edge, so
their confirmation is weak evidence on its own; a label other than "present" at either contradicts the
step-fraction account.

### 2026-12-01. Grid diagnostic under the old engine: load error and rerun

The first run of the post hoc grid diagnostic (dequantized twins of the real 4-bit checkpoints under
vLLM 0.6.6, finished 22:37 UTC) is discarded. The twins were written by transformers 5.10, which stores
the rotary base under `rope_parameters`; transformers 4.46 in the old image does not read that field
and fell back to a rotary base of 10,000 instead of 1,000,000. Both arms degenerated (test-case rates
near 1%, most samples without code), which the queue watcher flagged. The weights are unaffected. Each
twin's configuration is replaced by the configuration of its source model (original: Qwen/Qwen2.5-1.5B;
distilled: the general-base distilled checkpoint), the transformers 5.10 file is kept beside it, the
discarded records are kept outside the record directory, and the cell is rerun with unchanged
settings. No other cell read a configuration written by transformers 5 under the old image: the
real-kernel cells and the twin comparison ran under transformers 5.20, which reads the field.

### 2026-12-02. Second student size: a 5-bit cell

Written after the 0.5B measurement and before any evaluation cell of the 0.5B student exists. The
registered 4-bit cell carries no prediction and the 6- and 8-bit predictions lie far above the upper
edge of the rule, so they test it weakly. A 5-bit group-128 cell is added: its step fraction is 6.69%,
1.5 times the upper edge, so the rule predicts "present". It runs with the same three seeds, quantizer,
grid check, harness and settings as the other 0.5B cells, after the queued cells, and enters the
analysis like them (`logs/revision_spec_e4.json`: label, interaction). It is scored by the rule; a
label other than "present" contradicts the step-fraction account. The choice to add it was made after
the measurement, so it is reported as added after measurement, beside the registered cells.

### 2026-12-02. Second training seed of the general-base student

Written before the student below is trained. A reviewer names shared seeds as a confound, and every
quantized cell of the general-base track uses the training-seed-7 checkpoint, so intervals cover
problems and decoding but not training. The general-base student is trained once more with the same
recipe, teacher cache and configuration at training seed 101 (`scripts/train.py --seed 101`; the
seed also sets data order and the validation split), and its last-epoch checkpoint is evaluated.

Measurement and prediction. Its update is measured as in the 0.5B entry above
(`logs/weightstats_base_s101.json`, `logs/cos_ladder_base_s101_g128.json`), by the queue, after
training and before its first evaluation; the queue log timestamps both. The 0.5B rule (4.35% or more:
"present"; 2.53% or less: not "present"; between: no prediction) is applied mechanically to the
4- and 8-bit step fractions. The paper's claim at 4 bits group 128 is also tested directly: the gain
is predicted not "present" at 4 bits and "present" at bf16 and 8 bits.

Cells. Distilled arm only, at bf16 and at 4 and 8 bits with group 128 (simulated with
`scripts/quantize_int8.py`, grid-checked), one draw at decoding seed 2026, with the settings of the
three-draw cells. The original arm does not depend on the training seed: each cell is paired with the
seed-2026 original-arm record of the same precision from the three-draw cells (`base_bf16_s2026`,
`ladder_w4g128_s2026`, `ladder_w8g128_s2026`), which already exist and were generated with the same
settings.

Analysis. `scripts/revision_analysis.py` with its registered settings and
`logs/revision_spec_trainseed.json`: single-draw labels, bf16 as reference, interaction at 4 and 8 bits,
retention bound at 4 bits. If the bf16 interval does not lie above zero, the replicate is
uninformative. The seed-7 student's seed-2026 draw is reported beside it for comparison.

### 2026-12-02. Second student size: bf16 result and a one-draw 4-bit cell

Written after the three bf16 draws and the first 4-bit draw of the 0.5B student, before any other
quantized draw of it. The three-draw bf16 gap is +0.80 points [-0.79, +2.47] (solved problems +1.33
[-2.33, +5.00]), so the gain is not detected and, by the scoring rule above, the experiment is
uninformative: no prediction is scored.

The first 4-bit draw (seed 1234) gave the original 4.16 and the distilled 0.00 test-case rate, with 89%
of the distilled samples stopped at the 30,720-token limit; the draw took nine GPU-hours. The 4-bit cell
carries no prediction, and no draw can change a scored outcome, so its two remaining draws are not run
and the time goes to the training-seed replicate. The 4-bit cell is reported as one draw, descriptively,
and `logs/revision_spec_e4.json` lists only that draw for it. The 6-, 8- and 5-bit cells run as
registered, three draws each, and are reported descriptively.

### 2026-12-04. Second training seed: measured step fractions and predictions

Written after the seed-101 student was trained and measured (queue log: training done 11:48 UTC
2026-12-03, measurement done 11:51 UTC) and after its three cells ran, but before any of their records
was read. The update is `kd_delta_rel` = 0.0087 (training seed 7: 0.0089). At group 128
(`logs/weightstats_base_s101.json`, `logs/cos_ladder_base_s101_g128.json`):

| Bits | `noise_rel` | Step fraction | `kd_cos` | Prediction by the 0.5B rule |
|---|---|---|---|---|
| 4 | 0.127 | 1.99% | 0.194 | not "present" |
| 8 | 0.0070 | 36.1% | 0.802 | "present" |

Together with the direct test registered above, the predictions are: the gain is "present" at bf16
and at 8 bits and not "present" at 4 bits. Each single-draw cell is scored "confirmed" if its label
matches and "contradicted" otherwise; if the bf16 interval does not lie above zero, the replicate is
uninformative and no prediction is scored.

### 2026-12-04. Post hoc analyses for the manuscript

Written after every registered result above was read. Both analyses below are post hoc and are
labelled so wherever reported. They use `scripts/revision_analysis.py` with its registered settings.

1. Instruct-track interaction at 4 bits: the bf16 record (seed 1234) as reference and the two
   simulated 4-bit draws of the first submission (one original-arm record paired with each distilled
   draw), `logs/revision_spec_instruct_int4_posthoc.json`.
2. Interval for the single instruct real-kernel 4-bit draw, `logs/revision_spec_rkins.json`.

### 2026-12-04. Further draws: instruct real-kernel cell and second training seed

Written before any of the draws below exists. Post hoc, labelled so wherever reported. Both additions
answer the two thinnest cells of the revision: the instruct-track real-kernel 4-bit cell rests on one
draw without a bfloat16 control under its engine, and the second training seed rests on one draw per
precision.

1. Instruct track, real kernels (vLLM 0.33.0, the real-kernel image and settings of the general-base
   real-kernel cells, `config/config.yaml`): a bfloat16 control, both arms, at decoding seeds 1234, 42
   and 2026 (cells `rk_ins_bf16`, `rk_ins_bf16_s42`, `rk_ins_bf16_s2026`), and the 4-bit group-128
   compressed cell at seeds 42 and 2026 (`rk_ins_w4g128_s42`, `rk_ins_w4g128_s2026`), joining the
   existing seed-1234 draw. Analysis: `logs/revision_spec_rkins3.json`, bfloat16 control as reference,
   interaction and retention bound for the 4-bit cell.
2. Second training seed (seed 101), distilled arm only, at decoding seeds 1234 and 42, at bfloat16 and
   at 4 and 8 bits with group size 128 (simulated with `scripts/quantize_int8.py`, grid-checked),
   paired with the original-arm records of the same seed and precision used by the seed-7 three-draw
   cells. Analysis: `logs/revision_spec_trainseed3.json`, same quantities as
   `logs/revision_spec_trainseed.json`, now over three draws.

The single-draw seed-101 predictions stay scored as they were. The three-draw labels are reported
beside them; if a label differs from the single-draw label, both are stated. Every result is reported
whatever it shows, and no further draw is added to these cells.

### 2026-12-04. A test that separates step fraction from quantization noise: instruct track at 5 bits

Written before any instruct-track 5-bit cell exists. Within one student, the step fraction and the
relative quantization noise both change with bit width, so the base-track ladder cannot tell whether
the gain is lost because the update is small against the step or because 4-bit noise is large.
The instruct-track update is about half the base-track update, so at 5 bits with group size 128 its
step fraction is 2.21% (`logs/cos_ladder_instruct_g128.json`, `logs/weightstats_instruct.json`),
inside the region where every base-track cell is not present (2.53% or less), while its relative
quantization noise is that of the base-track 5-bit cell (0.0598 against 0.0592), where the gain is
present.

Predictions, fixed now:
- Step-fraction account (the 0.5B rule): 2.21% is 2.53% or less, so the instruct 5-bit gap is not
  "present" ("reversed" or "not detected").
- Noise-level alternative: the noise matches the base 5-bit cell, so the gap is "present".
A "present" label contradicts the step-fraction account and supports the noise-level alternative.

Cells: instruct track, original and distilled arms quantized at 5 bits with group size 128 by
`scripts/quantize_int8.py`, grid-checked, three draws at seeds 1234, 42 and 2026 (cells
`iladder_w5g128`, `iladder_w5g128_s42`, `iladder_w5g128_s2026`), vLLM 0.6.6 with the settings of the
three-draw cells. Analysis: `scripts/revision_analysis.py` with its registered settings and
`logs/revision_spec_instruct_w5.json` (label, interaction against the single instruct bf16 draw).
The result is reported whatever it shows.

### 2026-12-05. Overlapping cells and rerun

Written before any record named below was read. A queue-script error let the instruct 5-bit cell at
seed 1234 (`iladder_w5g128`) start while the instruct real-kernel bfloat16 control at seed 1234
(`rk_ins_bf16`) was in its test-execution phase, so the distilled arm of the control and the 5-bit
cell shared the GPU. The memory still held when each cell ended then made the GPU check abort every
later cell of both queues before any generation (`rk_ins_bf16_s42`, `rk_ins_bf16_s2026`,
`rk_ins_w4g128_s42`, `rk_ins_w4g128_s2026`, the six seed-101 cells, `iladder_w5g128_s42`,
`iladder_w5g128_s2026`). Sampling parameters and per-request seeds do not depend on what else runs
on the GPU, but memory pressure can change scheduling and preemption, so the records of the two
overlapping cells are discarded unread (kept outside the record directory) and both cells are rerun
in full. The cell launcher now waits for GPU memory to be released instead of aborting, and the
cells run in one sequential queue. Nothing else changes.

### 2026-12-05. A student trained with float32 master weights

Written before the student below is trained. Every student so far was trained with bfloat16 master
weights (`src/student/model.py`), and `logs/update_precision_{base,instruct}.json` show what that does:
50% of the general-base weights and 66% of the instruct weights are bit-identical after training,
and weights above 2^-6 in magnitude almost never change, because an update step at this learning
rate is below half a bfloat16 unit in the last place for them. The measured update, and so the step
fraction, may therefore be a property of bfloat16 training rather than of distillation.

The general-base student is trained again with the same recipe, teacher cache, data and training
seed 7, changing only the master precision: float32 weights and optimizer updates, bfloat16
computation for the forward pass and the loss (`training.master_dtype: float32` in
`config/config_general_fp32.yaml`). The final weights are stored in bfloat16, like every other
checkpoint, so they are served and quantized exactly as the other cells.

Measurement and prediction. After training and before any evaluation, the update is measured as in
the 0.5B entry (`logs/weightstats_base_fp32.json`, `logs/cos_ladder_base_fp32_g128.json`) together
with `logs/update_precision_base_fp32.json`, and the 0.5B rule (4.35% or more: "present"; 2.53% or
less: not "present"; in between: no prediction) is applied mechanically to the 4- and 8-bit step
fractions in a dated entry written before any of its cells is read.

Cells. Distilled arm only, at bfloat16 and at 4 and 8 bits with group size 128 (simulated with
`scripts/quantize_int8.py`, grid-checked), three draws at decoding seeds 1234, 42 and 2026, paired
with the seed-7 original-arm records of the same seed and precision, with the settings of the
three-draw cells. Analysis: `logs/revision_spec_fp32.json`, same quantities as
`logs/revision_spec_trainseed3.json`. If the bfloat16 interval does not lie above zero, the
experiment is uninformative. Every result is reported whatever it shows.

### 2026-12-05. Post hoc analyses prompted by an internal review

Written after the records involved were read. All are post hoc and labelled so wherever reported.
They use `scripts/revision_analysis.py` with its registered settings.

1. Split precision, paired against its co-quantized control: the distilled split-precision record
   against the distilled co-quantized record of the same configuration (think ratio 0.85, identical
   4-bit backbone grid), `logs/revision_spec_split_posthoc.json`.
2. External replication, interaction of the bfloat16 gap with the 4-bit gap,
   `logs/revision_spec_ext_interaction_posthoc.json`.
3. Precision of the bfloat16-trained updates, `scripts/update_precision.py`,
   `logs/update_precision_{base,instruct}.json`.

### 2026-12-05. Instruct 5-bit test: outcome

Written after the three instruct 5-bit draws were analysed with the registered settings
(`logs/revision_instruct_w5.json`). The test-rate gap is +3.02 [+0.29, +5.80] points, "present"; the
solved-count gap is +1.67 [-4.33, +8.00], "not detected"; the interaction with the instruct bfloat16
gap is +6.0 [+1.3, +10.8], "reduced". Scored as registered: the step-fraction prediction (not
"present" at 2.21%) is contradicted, and the noise-level alternative is supported. The result is
reported as such; the step-fraction band is not used as a predictor across tracks.

### 2026-12-05. Seed 101 at three draws: outcome

Written after `logs/revision_trainseed3.json` was produced with the registered settings. The two
further draws per cell were added after the single-draw labels were scored, so the three-draw labels
are reported beside, not instead of, the scored ones. bfloat16 +9.78 [+6.84, +12.86] points,
"present"; 8 bits +10.60 [+7.87, +13.43], "present", interaction -0.8 [-3.4, +1.8]; 4 bits -2.41
[-4.00, -0.83], "reversed", interaction +12.2 [+8.4, +16.1], "reduced". All three agree with the
registered predictions.

### 2026-12-05. Float32-master student: memory deviation

Written before the float32-master student is retrained and before any of its results exists. The
first training attempt ran out of GPU memory at step 1,630 of 5,283 (a long sample in the loss
chunk, with float32 weights and gradients leaving less headroom). The run is restarted from scratch
with one change: the loss over the vocabulary is computed in chunks of 128 positions instead of 512
(`training.loss_chunk` in `config/config_general_fp32.yaml`). This changes only the memory peak and
the order of floating-point summation, not the objective, data, schedule or seed. Everything else
in the float32-master entry stands.

### 2026-12-05. Float32-master student: second memory deviation

Written before the float32-master student is retrained and before any of its results exists. The
restart ran out of GPU memory again at step 1,640, this time in the backward pass of a checkpointed
layer. With float32 master weights the residual stream is also float32, so the activations saved at
each checkpoint take twice the memory they take in the main run, on the longest samples at the end
of the length curriculum. The run is restarted from scratch with one further change: the tensors the
student backbone saves for its backward pass at the width of the residual stream are kept in host
memory and copied back when needed (a saved-tensor hook, enabled only for float32 master weights).
These are exact copies, so the arithmetic is unchanged; on a 32,768-token sample the peak falls from
22.8 to 17.5 GiB, and padded batches of the same length stay below 20.6 GiB. Loss chunks stay at 128. Everything else in the float32-master entry stands.

### 2026-12-06. Float32-master student: checkpoint names

Written after training finished and before any measurement or evaluation of the float32-master
student. Training completed all 5,283 steps. Its saved checkpoints carried the `_orig_mod.` prefix
that `torch.compile` adds to parameter names, and a duplicate of the tied output embedding, so they
did not load. The names were corrected and the duplicate dropped; no tensor value was changed. Both
checkpoints now load with no missing or unexpected parameters, and the save code strips the prefix.

### 2026-12-06. Float32-master student: measured step fractions and predictions

Written after the float32-master student was trained and measured (queue log: training done 02:11
UTC, measurement done 02:16 UTC 2026-12-06) and before any of its cells has run. The update is
`kd_delta_rel` = 0.0134 (bfloat16 master, training seed 7: 0.0089; seed 101: 0.0087). 13.2% of the
linear weights are bit-identical after training (`logs/update_precision_base_fp32.json`), against
50.2% with bfloat16 master weights. At group 128 (`logs/weightstats_base_fp32.json`,
`logs/cos_ladder_base_fp32_g128.json`):

| Bits | `noise_rel` | Step fraction | `kd_cos` | Prediction by the 0.5B rule |
|---|---|---|---|---|
| 4 | 0.127 | 3.06% | 0.198 | none (between 2.53% and 4.35%) |
| 8 | 0.0070 | 55.4% | 0.808 | "present" |

Predictions, fixed now:
- 0.5B rule: the 8-bit gap is "present"; the 4-bit step fraction lies between the two edges, so the
  rule makes no prediction there.
- Noise-level alternative: 4-bit noise is that of every other 4-bit round-to-nearest cell (0.127),
  so the 4-bit gap is reduced, with the interaction against bfloat16 above zero; 8-bit noise is
  0.0070, so the 8-bit gap is "present".
The bfloat16 gap is expected "present"; if its interval does not lie above zero, the experiment is
uninformative and no prediction is scored. Cells, decoding seeds and analysis are those of the
float32-master entry (`logs/revision_spec_fp32.json`).

### 2026-12-07. Float32-master student: outcome

Written after the nine cells were analysed with `logs/revision_spec_fp32.json`
(`logs/revision_fp32.json`). Test-case-rate gaps over three draws: bfloat16 +7.5 [+4.9, +10.0],
"present", so the experiment is informative; 8 bits +7.3 [+5.1, +9.6], "present", interaction +0.1
[-2.7, +2.9]; 4 bits +10.0 [+7.4, +12.7], "present", interaction -2.5 [-5.8, +0.7]. Solved-problem
gaps are "present" in all three cells (4 bits: +15.7 [+8.7, +23.0]).

Scoring. The 0.5B rule's 8-bit prediction ("present") is confirmed; it made no 4-bit prediction. The
noise-level alternative's 8-bit prediction is confirmed and its 4-bit prediction (a reduced gain,
interaction above zero) is not: the interaction interval contains zero and its point estimate is
negative.

Descriptive, not registered. The 4-bit checkpoint passed the grid check (16 distinct values per
128-value window). At 4 bits the distilled model answers with about 200 generated tokens per sample,
against about 8,300 at bfloat16 and 8 bits (vLLM throughput logs), and truncates on 1 to 5 problems
per draw, against 96 to 117 for the seed-101 bfloat16-master student at 4 bits. The gain at 4 bits is thus
kept with a change of behaviour, from long reasoning to short direct answers. This is one training
run; no second seed of the float32-master student was trained.

### 2026-12-07. Float32-master student: second training seed

Written before the student below is trained. The float32-master result rests on one training run,
so the same recipe and configuration (`config/config_general_fp32.yaml`, with the memory settings and
save fix of the entries above) is trained once more at training seed 101 (`scripts/train.py --seed
101`). Its update is measured as before (`logs/weightstats_base_fp32_s101.json`,
`logs/cos_ladder_base_fp32_s101_g128.json`, `logs/update_precision_base_fp32_s101.json`) before any
evaluation.

Predictions, fixed now, from the seed-7 float32-master result: the bfloat16 gap is "present"; the
4-bit gap is "present" and its interaction against bfloat16 does not lie above zero (no detectable
reduction). Descriptive expectation: at 4 bits the model answers far more briefly than at bfloat16.

Cells. Distilled arm only, at bfloat16 and at 4 bits with group size 128 (simulated with
`scripts/quantize_int8.py`, grid-checked), three draws at decoding seeds 1234, 42 and 2026, paired
with the seed-7 original-arm records of the same seed and precision. The 8-bit cell is not run: it
was "present" with no detectable interaction for both bfloat16- and float32-master students. Analysis:
`logs/revision_spec_fp32_s101.json`. If the bfloat16 interval does not lie above zero, the replicate
is uninformative. Every result is reported whatever it shows.

### 2026-12-07. Float32-master second seed: measured update

Recorded after training and measurement and before any evaluation result of this student was read.
The update is 1.34% of the weight norm (`kd_delta_rel` 0.01344, seed 7: 0.01344), 13.2% of the
linear weights are unchanged (seed 7: 13.2%), the relative 4-bit quantization noise is 0.127, and the
4-bit step fraction is 3.06% (seed 7: 3.06%). The predictions of the entry above are unchanged.

### 2026-12-07. Float32-master second seed: outcome

Analysis `logs/revision_fp32_s101.json` (`scripts/revision_analysis.py --spec
logs/revision_spec_fp32_s101.json`). The 4-bit checkpoint passed the grid check (16 distinct values per
128-value window).

| Cell | Gap, test-case rate points [95% CI] | Label | Interaction [95% CI] | Solved [95% CI] |
|---|---|---|---|---|
| bf16 | +8.6 [+6.0, +11.4] | present | | +12.3 [+6.0, +19.3] |
| W4, g128 | +8.6 [+6.1, +11.2] | present | +0.1 [-2.8, +3.0] | +15.3 [+9.3, +22.0] |

Both predictions are confirmed: the bfloat16 gap is present, and the 4-bit gap is present with an
interaction that does not lie above zero.

Descriptive, not registered. Problems with a truncated sample, distilled arm, per draw (seeds 1234, 42,
2026): 1, 0, 0 at bfloat16 and 7, 5, 3 at 4 bits. Generated tokens per sample, estimated from the vLLM
throughput lines (output tokens per second times elapsed time, summed over the generate calls of a run,
divided by 1,140 samples): about 1,800 at bfloat16 and 420 at 4 bits.

Correction to the seed-7 outcome entry above. Its figures of about 200 generated tokens per sample at
4 bits and about 8,300 at bfloat16 and 8 bits came from a first reading of the same logs. Recomputed
with the method just described, counting each generate call once, the seed-7 figures are about 360 at
4 bits, 8,400 at bfloat16 and 8,600 at 8 bits. The conclusion is unchanged: at 4 bits the model answers
far more briefly. For comparison, the bfloat16-master seed-101 student generates about 4,400 tokens per
sample at 4 bits.

### 2026-12-07. Rounding correction

The seed-7 float32-master 8-bit interval in the outcome entry above, [+5.1, +9.6], rounds from
[5.047, 9.636] in `logs/revision_fp32.json` and is [+5.0, +9.6]. No label changes.

### 2026-12-17. Students trained in revision: incomplete teacher cache

Found while checking the manuscript against the training logs, after every result was read. The four
students trained under this addendum (general-base bf16 at training seed 101, float32 at seeds 7 and
101, and the 0.5B student) were trained with 380 of the 2,600 teacher cache files missing from the
training machine. Their logs report 1,530 verified teacher traces (1,377 for training, 153 for
validation) and 5,463 short traces, where the original students had 1,809 (1,628 and 181) and 5,385.
The entries above that state an unchanged teacher cache are wrong on this point. The four students
share the same reduced set, so comparisons among them are matched in data. Comparisons between them
and the original seed-7 student are not. No run was repeated and no label changes.

### 2026-12-17. Float32-master student on the complete teacher cache

Written before the student below is trained. The entry above leaves the seed-7 comparison of float32
with bfloat16 master weights unmatched in data. The missing cache files have been found, and the
float32-master student is trained once more at training seed 7 on the complete cache, with
`config/config_general_fp32.yaml` and the memory settings and save fix of the earlier entries. Training
starts only if the data loader reports the corpus of the original seed-7 student: 1,628 teacher and
5,385 short training traces and 181 validation traces. The existing seed-7 float32 result stays in the
record and is reported beside this one.

After training and before any evaluation result is read, the update is measured as before
(`logs/weightstats_base_fp32full.json`, `logs/cos_ladder_base_fp32full_g128.json`,
`logs/update_precision_base_fp32full.json`).

Predictions, fixed now, from the two float32-master results: the bfloat16 gap is "present"; the 4-bit
gap is "present" and its interaction against bfloat16 does not lie above zero; the 8-bit gap is
"present". Matched contrast, predicted above zero: the 4-bit gap of this student minus the 4-bit gap of
the bfloat16-master seed-7 student (`logs/revision_spec_fp32full_contrast.json`, read from the
`reference_minus_cell` field). If the 4-bit prediction or the contrast fails, the statement that master
precision decides the 4-bit outcome is withdrawn from the manuscript for seed 7 and the
disagreement between the runs is reported.

Cells. Distilled arm only, at bfloat16 and at 4 and 8 bits with group size 128 (simulated with
`scripts/quantize_int8.py`, grid-checked), three draws at decoding seeds 1234, 42 and 2026, paired with
the seed-7 original-arm records of the same seed and precision, with the settings of the three-draw
cells. Analysis: `logs/revision_spec_fp32full.json`. If the bfloat16 interval does not lie above zero,
the experiment is uninformative. Every result is reported whatever it shows.

Post hoc, on records that exist and whose separate results are known: the same contrast at training
seed 101, where both students already share their data (`logs/revision_spec_seed101_contrast.json`).

Outcome of the post hoc contrast at training seed 101, read 2026-12-17 before the new student was
trained (`logs/revision_seed101_contrast.json`): at 4 bits the gap of the float32-master student is
11.0 points [+8.3, +13.7] larger than the gap of the bfloat16-master student trained on the same data
with the same seed.

Outcome of the float32-master student on the complete cache, read 2026-12-19. The data loader
reported 1,628 teacher and 5,385 short training traces and 181 validation traces, so training ran on
the corpus of the original seed-7 student. Measured before evaluation: 12.98% of the linear weights
are bit-identical to their starting values, the update is 1.37% of the weight norm, the step fraction
is 3.11% at 4 bits and 56.3% at 8 bits, and `kd_cos` at 4 bits is 0.199. Results
(`logs/revision_fp32full.json`, `logs/revision_fp32full_contrast.json`), test-rate gap with 95%
interval: bfloat16 +6.50 [+3.80, +9.27], "present"; 4 bits +6.87 [+4.55, +9.36], "present",
interaction -0.37 [-3.29, +2.53]; 8 bits +8.19 [+5.56, +10.96], "present", interaction -1.69
[-4.70, +1.33]. The matched contrast, the 4-bit gap of this student minus that of the
bfloat16-master seed-7 student, is +10.03 [+7.82, +12.45]. Every prediction above is confirmed and
the seed-7 statement stands.

Descriptive, not registered. Estimated from the engine's throughput logs, the student generates about
9,900 tokens per sample at bfloat16, 9,800 at 8 bits and 5,400 at 4 bits. Problems with a truncated
sample in the distilled arm, per draw at decoding seeds 1234, 42 and 2026: 4, 4 and 1 at bfloat16;
4, 0 and 3 at 8 bits; 19, 14 and 14 at 4 bits, against 157, 144 and 153 for the bfloat16-master
seed-7 student at 4 bits.

### 2026-12-19. Cross-entropy-only control and current GPTQ toolchain

Written on 2026-12-19, before any training or evaluation it governs, with every other result of this
study known. It was kept on the training machine and not committed here first, which departs from the
rule that a registration is committed before the runs it governs: the queue logged the file's sha256
when it started, and this entry is committed after the runs. A first version (sha256 530c9244...) was
replaced three minutes after the queue first started, when the first GPTQ call failed on start-up
because the quantization environment has a CPU-only torch; no checkpoint, training run or evaluation
existed then. The amendment moved GPTQ to the CPU and fixed 128 calibration sequences. The governing
version, sha256 239cd0ccf059a86973414767c78a2937aeb45f3cc7515890909713090ce159c6, logged at
2026-12-19 06:25 UTC, follows unchanged.

> 1. CE-only control on teacher traces (sequence-level KD)
> Student Qwen2.5-1.5B, config/config_general_sft.yaml: identical to config/config_general.yaml (same
> data mix of 1628 R1 traces and 5385 short-CoT traces, seed 7, bfloat16 master weights, 3 epochs,
> NEFTune, schedule) except alpha = 0.0, so the token-level KD term is off and the loss is
> cross-entropy on the same traces. This also raises the cross-entropy weight from 0.3 to 1.0; the
> update norm is measured (analyze_weight_quant, cos_ladder, update_precision) and reported next to
> the KD student.
> Cells: bfloat16, simulated RTN W4 g128, three draws each (seeds 1234, 42, 2026) on vLLM 0.6.6;
> bfloat16 three draws on vLLM 0.33.0. Each is paired with the existing original-model records of the
> same seed and engine.
>
> Contrasts (paired bootstrap over problems, 20,000 resamples, seed 12345, draws pooled as in the
> paper):
> P1 primary: KD student minus CE-only student at bfloat16, vLLM 0.6.6.
> P2: interaction (KD minus original) minus (CE-only minus original), at W4 versus bfloat16: does the
> 4-bit loss belong to logit KD or to any bfloat16 fine-tune of this size.
> P3: CE-only gain over the original at bfloat16 and at W4 (descriptive retention).
> P4: P1 on vLLM 0.33.0.
> Metric: the paper's primary metric (first-sample test-case rate). The per-problem macro average over
> all five samples is computed for every contrast as a robustness check; a sign disagreement is
> reported.
> Labels: present when the 95% interval excludes 0 in the stated direction, reversed when it excludes
> 0 in the other direction, not detected otherwise. Every not-detected label is reported with the
> minimum detectable effect (2.8 times the bootstrap standard error).
> No directional prediction is registered. Limitation stated in advance: one training seed per arm;
> the bootstrap over problems does not cover training-seed variance.
>
> 2. GPTQ W4A16 g128 with the current toolchain
> llm-compressor GPTQ in the real-kernel image (versions logged), 128 calibration sequences of at most
> 2048 tokens built from the dataset reference solutions of the training split (--calib-source
> reference), identical for both arms, default dampening, run on CPU because the real-kernel image has
> a CPU-only torch. Compressed checkpoints served by vLLM 0.33.0 with Marlin kernels. Base track and
> instruct track, original and distilled arms, three draws each, compared with the existing
> real-kernel RTN W4 cells on the same engine.
> Sanity gate: if the original arm's GPTQ W4 test-case rate falls below its RTN W4 rate by more than
> the RTN cell's own 95% interval width, the GPTQ result is reported as a toolchain failure and not
> interpreted.
>
> 3. CPU-only reanalysis of existing records (no new generations)
> Engine shift: which arm moves between vLLM 0.6.6 and 0.33.0, per-problem flips, truncation and
> empty-sample rates. Metric robustness: macro all-sample intervals for the headline contrasts.
> Failure taxonomy (no code block, truncation, parse failure, missing function, wrong answer) for both
> arms.

Toolchain logged for the GPTQ cells: llmcompressor 0.12.0.3, compressed-tensors 0.17.1, torch
2.12.0+cpu.

Outcome, read 2026-12-21. The data loader reported 1,628 teacher and 5,385 short training traces and
181 validation traces. Measured before evaluation: the control's update is 0.91% of the weight norm
(KD student 0.89%), 50.2% of its linear weights are bit-identical to their starting values (50.2%),
and `kd_cos` at 4 bits is 0.196 (0.194). Analyses: `logs/revision_sft.json`,
`logs/revision_sft_contrast.json`, `logs/revision_sft_rk.json`, `logs/revision_gptq_base.json`,
`logs/revision_gptq_ins.json`, `logs/revision_gptq_gate.json`, `logs/revision_xq_cpu.json`, each with
its `logs/revision_spec_*.json`, written by `scripts/xq_analysis.py` (bootstrap of
`scripts/revision_analysis.py` plus standard errors and the macro metric) and
`scripts/xq_reanalysis.py` (engine shift and failure taxonomy). Test-rate gaps with 95% intervals:
- P1: +1.04 [-1.13, +3.29], not detected, MDE 3.16; solved -0.67 [-5.00, +3.67]; macro +0.59
  [-0.35, +1.57], not detected.
- P2, KD minus control at W4: +0.89 [-0.74, +2.56], not detected, MDE 2.34; macro +1.13 [+0.27,
  +2.13], present (same sign, different label). Difference of the interactions, bfloat16 minus W4:
  +0.15 [-2.75, +3.07], not detected, MDE 4.18.
- P3: control gain +8.49 [+5.41, +11.56] at bfloat16, present; -4.05 [-5.77, -2.35] at W4, reversed;
  interaction +12.54 [+8.81, +16.36].
- P4: -1.39 [-3.30, +0.53], not detected, MDE 2.74; macro -0.75 [-1.65, +0.11], not detected. The sign
  differs from P1.
- GPTQ sanity gate: passed on both tracks. Original arm, GPTQ minus RTN: base +3.82 [+1.35, +6.39],
  instruct +3.42 [+0.82, +6.08].
- GPTQ base: +6.44 [+3.83, +9.09], present; interaction against the bfloat16 control -1.26 [-4.67,
  +2.14], not distinguishable, MDE 4.89; no retention fraction excluded. RTN on the same engine -2.05
  [-4.14, +0.22].
- GPTQ instruct: +4.21 [+1.69, +6.86], present; interaction +3.52 [+0.09, +6.88], reduced; retention of
  89.8% or more excluded; solved +2.33 [-3.00, +8.00], not detected.
- Engine shift, first-sample test rate from vLLM 0.6.6 to 0.33.0: original +2.47, KD student -1.88,
  control +0.55 points; per-problem solve flips in both directions in every arm and draw
  (`engine_flips_solved`).
