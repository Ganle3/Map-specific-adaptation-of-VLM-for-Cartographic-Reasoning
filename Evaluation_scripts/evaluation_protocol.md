# Evaluation protocol

This is the single protocol document for checkpoint evaluation and GRPO reward
in this repository. An *accuracy* is the mean of binary per-question decisions;
continuous rewards and supplementary F1/RWP are never substituted for it.
Keep the gold split, prompt, generation settings, checkpoint identity, judge
model, and this protocol version fixed when comparing checkpoints.

## Responsibilities

| Location | Responsibility |
| --- | --- |
| `scoring/mapwise.py`, `scoring/mapverse.py` | Dataset-specific **online GRPO** reward routing, each supporting `binary` and `continuous`. |
| `scoring/common.py` | Pure shared reward primitives. |
| `scoring/mapwise_exact.py`, `scoring/mapverse_exact.py`, `scoring/mapwise_benchmark.py` | Strict and historical MapWise parsing rules, now owned by `scoring/`; old entry points are temporary compatibility files. |
| `checkpoint_eval/infer.py` | Load one checkpoint via a backend, generate predictions, record output-token count and generation seconds. Supports `--start-index`, `--limit` and validated `--resume`; no scoring. |
| `checkpoint_eval/loaders/` | `vlm.py` owns Qwen/Gemma loading and generation primitives; `adapter_only.py` is the thin PEFT backend. `ministral3.py` uses Mistral's native multimodal tokenizer. `relay.py` selects the trained Qwen relay placement from checkpoint metadata and reuses the training architecture; select it with `--backend-module checkpoint_eval.loaders.relay`. `e2.py` preserves the historical E2 loading variant. |
| `checkpoint_eval/evaluate.py` | Score stored predictions without loading the VLM. |
| `checkpoint_eval/evaluators/` | Four dataset-specific **offline** accuracy rules. FRIEDA's direction/distance logic and `orientation.pkl` live here; VISQAM rules are local, with gold parsing under `datasets/`. |
| `checkpoint_eval/report.py` | Uniform overall/by-type accuracy and efficiency summaries. |
| `GRPO_ablation/` | Historical jobs, ablations, plots and diagnostics; not the canonical offline protocol. |

`Training_scripts/reward_functions/answer_type_rewards.py` and
`scoring/answer_type_rewards.py` remain compatibility dispatchers so existing
GRPO jobs keep working. They call the dataset-specific `scoring` modules.
FRIEDA and VISQAM have no new GRPO reward entry point.

## Dataset rules

| Dataset | Gold field and grouping | Offline correctness | Supplementary metric |
| --- | --- | --- | --- |
| MapWise | `ground_truth_type`; `template_no=43` is **Rank** even if tagged List; Range also needs `c_or_d` | Strict 0/1 from the MapWise parser for Binary, Count, Range and Single; exact entity-set equality for List; exact ordered-group equality for Rank | List entity F1; Rank RWP and entity F1. |
| MapVerse | `answer_type` | Strict 0/1 for Boolean, Counting, Single Entity, Listing and Ranking. Boolean can contain categorical answers, not only Yes/No. | Listing set F1; Ranking RWP. |
| FRIEDA | `answer_type` (`textual`, `distance`, `cardinal`) | Text: deterministic normalization, then semantic judge if needed. Distance: unit-aware relative error ≤20%. Cardinal: gold or adjacent direction accepted. | Distance absolute percentage error where parseable. |
| VISQAM | `structural` and `semantic` (no answer-type tag) | Yes/No `verify`: deterministic leading Yes/No. Other QA: normalized exact, then semantic judge. Empty gold and unresolved question templates are excluded. | Accuracy also summarized by `structural` and `semantic`; no GRPO reward. |

The older `Datasets/Subset_MapVerse/MapVerse_non_choropleth_test_2000.json`
contains 49 Reasoning rows. Both inference and scoring reject such rows by
default; pass the same explicit `--exclude-reasoning` flag to both commands.
The newer `Datasets/Subset_MapVerse/Train_Test/MapVerse_test_2000.json` is a
different curated split: all 2,000 rows are non-Reasoning, so it needs no
exclusion flag. Do not conflate the two gold files in a comparison.
The current revision retains all 8,000 training rows, including 502 Ranking
rows. Its 2,000 test rows contain the other 152 Ranking questions from
`MapVerse/data/typed_questions.csv`: 12 previously present plus 140 added in
place of 140 Single Entity questions. The 140 additions use existing semantic
L2/L3 annotations, come from 17 additional images, and do not overlap any
training image. The test remains balanced at 400 questions per ability level.
`Train_Test/MapVerse_train_test_10000.json` records the **original** split's
summary, so its test answer-type and image counts predate this revision.

The MapWise train sample contains one `template_no=43` row whose question is
explicitly Yes/No and whose gold is `Yes`, despite its List tag. The offline
reader marks this as `template_43_binary_source_error` and scores it as Binary
without editing the source JSON. All other template-43 rows remain Rank.

All scored questions, including missing predictions, remain in the accuracy
denominator. The report has `overall` and `by_answer_type` (VISQAM uses
`structural` as the answer-type grouping), each with `total`, `correct`,
`accuracy`, and applicable supplementary metric means. The overall accuracy is
always one strict binary decision per gold QA. For MapVerse, Reasoning is **not**
part of this protocol: the reader fails loudly if such a row remains in the
specified train/test split. This does not modify the source data files.
MapVerse Listing is interpreted as a set of comma/semicolon-separated items;
unparseable or semantically phrased lists need a curated rule before being
included in a publication-quality comparison. The current deterministic rule
does not silently invoke an LLM judge for them.
For List questions the offline report also includes entity precision, recall,
and F1; for Rank it includes RWP. Missing final answers receive zero on these
supplementary list/rank metrics, so their means use the complete type-specific
gold denominator rather than only parseable predictions.

Online GRPO `binary` reward equals strict 0/1. `continuous` reward retains
partial-credit rules (MapWise count ratio, continuous-range IoU, List F1,
Rank RWP×entity F1; MapVerse count distance, token F1, List F1 and Rank RWP).
Those are **training rewards**, not offline accuracy. Existing historical
FRIEDA training code is outside this new GRPO reward scope.

## Prediction and efficiency contract

The stable IDs are MapWise `source_index`, MapVerse `source_row`, FRIEDA
`question_ref`, and VISQAM `<image_id>:<zero-based qa_index>`. When the first
two source IDs are absent, the gold-file row index is used; the chosen gold
file and order must then be preserved. Duplicate IDs fail validation.

`infer.py` writes one JSONL record per gold question with `sample_id`,
`raw_response`, `final_answer`, `generated_tokens`, `inference_seconds`,
model/checkpoint identity, and generation settings. The token count is **output
tokens only**, including any generated reasoning and end token, not prompt or
vision tokens. The generation timer starts before image/prompt preparation and
ends after decoding; it does not include model load, judge load or judging.
`final_answer` is saved only when the response contains an explicit
`Final answer:` marker. This permits a reproducible efficiency filter.

Mean inference seconds and mean generated tokens use the **same subset**:
nonempty raw response; nonempty explicit final answer; final answer differs
from raw response; both measurements are finite and nonnegative. Missing or
malformed final answers remain in accuracy but are excluded from both means;
the report records exclusion reasons and counts. This matches the existing
FRIEDA outlier policy. Judge seconds are reported separately, only for items
that actually invoke the judge. No-judge smoke runs must not be presented as
final FRIEDA/VISQAM benchmark results.

For FRIEDA/VISQAM the current default judge is
`mistralai/Ministral-8B-Instruct-2410` in 4-bit, matching existing local runs.
This is **not** the Mistral Small 3.1 checkpoint named in the FRIEDA paper;
record the actual judge model in every reported result.

## Commands

```powershell
python Evaluation_scripts/checkpoint_eval/infer.py `
  --dataset mapwise --gold path/to/gold.json `
  --image-root path/to/MapWise_root `
  --model MODEL_ID --checkpoint path/to/adapter `
  --output path/to/predictions.jsonl

python Evaluation_scripts/checkpoint_eval/evaluate.py `
  --dataset mapwise --gold path/to/gold.json `
  --predictions path/to/predictions.jsonl `
  --output path/to/evaluation.json
```

Use the same `--gold` file for inference and scoring. For VISQAM,
`--image-root` is the directory containing `images/`; for FRIEDA it is the
root relative to `image_urls`; for MapVerse it is the directory containing
`image_name` files. `--backend-module` selects a learnable-token backend
implementing the same `Backend(...).generate(image_paths, prompt,
max_new_tokens, question=original_question)` contract as `loaders/adapter_only.py`.
The built-in `checkpoint_eval.loaders.relay` backend selects the trained policy
from checkpoint metadata: adapter-only, decoder relay variants, encoder relay,
or vision registers. Encoder relays and vision registers use the same learned
parameters independently on each image, then preserve the image order in the
decoder; evaluation can therefore accept multi-image FRIEDA examples even though
these policies were trained with one image per question. This is an extension to
a new input regime, not a training-validated guarantee of two-image accuracy.
`--max-pixels` is a per-image cap and may be lowered for a multi-image GPU
memory check, but cannot exceed the cap saved in the checkpoint.
Run a one-image and two-image GPU smoke test before a full benchmark. Historical one-based
`dataset_index` records are accepted only if their stored question exactly
matches the corresponding gold-file question; score one checkpoint step per
prediction file.

For a joint LoRA/relay checkpoint, `--checkpoint-components full` (default)
loads its adjacent PEFT adapter and learned relay policy. The ablation
`--checkpoint-components relay_only` loads the same learned relay policy on
the unadapted Qwen3-VL base, without loading LoRA weights; the adjacent
`adapter_config.json` is read only to verify the intended base-model identity.
The mode is stored in every prediction and checked on resume, so a joint run
cannot be resumed as relay-only. These are different inference conditions;
separate output directories and compare them with the same gold, prompt,
quantization, pixel cap, and generation budget. In particular, the
`relay3_mapwise2131_fresh_rank32_continuous_r8_1gpu_25830156` run has eight
decoder relay tokens (`r8`), not four. Its two Euler wrappers are
`eval_relay3_mapwise2131_6000_full_three_datasets.sbatch` and
`eval_relay3_mapwise2131_6000_relay_only_three_datasets.sbatch`; both use the
shared `evaluate_learnable_checkpoint_three_datasets.sh` driver.

The same checkpoint also supports three adapter-preserving ablations:
`adapter_only` loads the trained LoRA but inserts no relay; `adapter_relay_first4`
and `adapter_relay_last4` load the same LoRA and respectively insert rows 0–3
or 4–7 of the eight learned decoder relay embeddings. The complete policy
state is validated before a half-bank is selected; the first and last four
are original checkpoint rows, not newly initialized tokens. These conditions
have separate Euler wrappers named
`eval_relay3_mapwise2131_6000_adapter_*_three_datasets.sbatch` and independent
output directories. They test inference-time contributions of jointly trained
components, not the performance of independently trained four-token models.
For datasets with ability labels, reports include `by_ability_level` and the
cross-tab `by_ability_level_and_answer_type`; cells retain the same strict
accuracy, supplementary metrics, and efficiency inclusion rules as `overall`.
After all four conditions finish for a dataset, run
`checkpoint_eval/compare_ablations.py --full FULL/report.json --adapter-only
ADAPTER/report.json --first4 FIRST/report.json --last4 LAST/report.json
--output comparison.csv`. This compares matched questions and settings before
writing per-group accuracy deltas versus both full and adapter-only. The
comparison rejects incomplete predictions or mismatched gold files, prompts,
models, generation limits, judge settings, and group denominators. Run it
separately for MapWise, MapVerse, and FRIEDA.

The historical `run_frieda.py`, `run_mapwise.py`, and `GRPO_ablation` scripts
remain temporarily for GPU regression and old Euler jobs. The new scoring and
adapter-only paths no longer import them. Do not mix their outputs with the
new protocol without confirming prompt, extraction, and denominator. The
standalone `test_sample.py` is superseded by `infer.py --limit 1` plus
`evaluate.py --limit 1`.

## Original-model baseline matrix on Euler

`Euler_results/VisionLoRA/debug50/jobs/original_models_three_datasets.sbatch`
runs one 120-hour Slurm job on one RTX 4090, processing four original models by
three gold files sequentially. Qwen and Ministral use NF4 4-bit base weights
with BF16 compute and double quantization; Gemma 4 uses unquantized BF16
weights. All use no adapter, greedy generation, and a
1,000,000-pixel cap on each source image before model preprocessing. The
output budget is 10,000 tokens for Qwen3-VL-8B-Thinking,
Ministral-3-8B-Reasoning-2512, and Gemma-4-E4B-it; Qwen3-VL-8B-Instruct
uses 2,048 tokens. Instruct receives a direct-answer prompt, while the other
three receive a visible-reasoning prompt. Gemma's chat-template thinking mode
is enabled; Qwen Thinking and Ministral use their native/default mode plus
the visible-reasoning prompt. These settings request, but cannot guarantee,
reasoning text for every question. `response_style` is recorded in each
prediction and checked on resume. The shared driver defaults to the
`original_models_three_datasets_nf4_1mp_modes_v2` output root. The three
model-specific rerun wrappers instead target the original
`original_models_three_datasets_nf4_1mp` root and default to `FRESH_RUN=1`:
they move each selected pair's old `predictions.jsonl` and `report.json` to
`.previous-<Slurm job ID>` files and write new results at the original paths.
The Qwen Thinking rerun also uses the new reasoning prompt, bringing its
three datasets onto the same prompt protocol as the other reasoning baselines.
The previously completed Qwen Instruct FRIEDA report used a reasoning prompt,
so its fresh run changes to the direct-answer protocol.
Each model/dataset pair writes `predictions.jsonl` and `report.json` under one
model/dataset directory. The report contains strict accuracy by answer type,
mean inference seconds, mean generated tokens, and separate FRIEDA judge time.
An `EVAL_LIMIT` smoke test uses the same FRIEDA judge as the full run.
The inference job uses `--fail-on-error` so incompatible model APIs cannot
silently become a batch of zero-score predictions. A stopped run can be
resubmitted with the same output root: completed prediction rows are skipped
and remaining pairs run in order. To smoke-test all combinations before the full run, submit
`sbatch --export=ALL,EVAL_LIMIT=2
Euler_results/VisionLoRA/debug50/jobs/original_models_three_datasets.sbatch`;
smoke outputs go under `smoke_2/` so they cannot be mixed with full results.

Qwen IDs must be present in Euler's offline HF cache, or the
`QWEN_THINKING`/`QWEN_INSTRUCT` environment variables must point to complete
local weight directories. The default Ministral and Gemma paths match earlier
Euler jobs and may also be overridden. For Ministral the container needs
Transformers 5 and a compatible `mistral-common` with image support. The
current Euler container's Transformers import requires `ReasoningEffort`, so
the isolated scratch user base uses `mistral-common[image]==1.10.0`; Gemma 4
needs a Transformers build exporting `AutoModelForMultimodalLM`. The FRIEDA
judge defaults to Euler's local Ministral-8B-Instruct-2410.

`original_qwen_instruct_three_datasets.sbatch` runs only Qwen Instruct's
three datasets (pairs 3-5) under the new direct-answer protocol. It explicitly
uses the local scratch Qwen3-VL-8B-Instruct snapshot, because the evaluation
container is offline and its dedicated HF cache need not contain that model.
`original_qwen_thinking_three_datasets.sbatch` runs only Qwen Thinking's three
datasets (pairs 0-2) with the new reasoning prompt, NF4/BF16 compute,
10,000 generated tokens, and the same 1M-pixel image cap. It defaults to a
fresh run with recoverable backups at the historical output paths. If its
HF model ID is not cached in the offline container, set `QWEN_THINKING` to a
complete local model directory when submitting.

After the two Qwen baselines finish, separate Euler jobs
`original_ministral_three_datasets.sbatch` and
`original_gemma_three_datasets.sbatch` run pairs 6–8 and 9–11 respectively.
They use the same driver, datasets, original output root, and `--resume` rules but have
separate one-GPU allocations and Slurm logs. The Ministral job sets an isolated
`PYTHONUSERBASE` in scratch; the Gemma job does not use it. All four wrappers
default to a fresh run even if an old report exists. The Gemma BF16 rerun
retains the historical `original_models_three_datasets_nf4_1mp` output root:
the active prediction/report paths are replaced, while old files are backed
up as `.previous-<Slurm job ID>` before inference starts. For a restart after an
interruption, submit with `--export=ALL,FRESH_RUN=0`: `infer.py --resume` then
skips completed rows while the evaluator regenerates each pair's report.
For a Ministral restart after a FRIEDA multi-image failure, use
`--export=ALL,FRESH_RUN=0,RESUME_FROM_PAIR=8` with
`original_ministral_three_datasets.sbatch`. The Ministral loader obtains
variable-size multi-image arrays without forcing an early NumPy stack, pads
the processed pixel tensors only on the right/bottom, and passes the original
per-image `image_sizes` to Pixtral. This resumes the existing FRIEDA prediction
JSONL without touching completed MapWise/MapVerse pairs or rescoring them.

`eval_adapter_only_mapverse8000_checkpoint8000_three_datasets.sbatch` evaluates
the MapVerse-trained rank-32 adapter-only checkpoint at step 8000 on the same
MapWise, MapVerse, and FRIEDA gold files. It passes the native
`checkpoint-8000.pt` to `checkpoint_eval.loaders.relay`, which locates the
sibling `checkpoint-8000/` PEFT adapter and uses the training-side native
Qwen prefill. The job uses NF4/BF16, a 1M source-pixel cap, 10,000 generated
tokens, the reasoning response style, and a separate checkpoint output root.
`EVAL_LIMIT=N` runs a separate `smoke_N/` slice. For a pure base-plus-LoRA
inference comparison against the original model's `adapter_only` loader, use
the sibling PEFT directory with that loader instead of the `.pt` file.

For the 140 newly added Ranking questions, use
`Euler_results/VisionLoRA/debug50/jobs/eval_mapverse_new140_six_models.sbatch`.
It uses the pinned `datasets/mapverse_new140_source_rows.json` manifest to
select the 140 new IDs into a standalone gold subset, then
generates fresh predictions with the current `direct` prompt for Qwen Instruct
and current `reasoning` prompt for the other five models. Each model gets a
separate 140-question report and output directory. This does not produce a
revised 2,000-question report; no old answers or prompt metadata are reused.
The older `refresh_mapverse_ranking152_six_models.sbatch` would mix old and
new generations unless the old prompt settings are verified, so do not use it
for a uniform current-prompt comparison.

`eval_adapter_only_mapwise_extend600_checkpoint8000_three_datasets.sbatch`
uses the same three-dataset protocol for the MapWise-extend600 rank-32
adapter-only checkpoint at step 8000. It loads the training-native
`checkpoint-8000.pt` together with its sibling PEFT adapter directory, and
writes to a separate `adapter_only_mapwise_extend600_23911083_checkpoint8000_nf4_1mp_reasoning`
benchmark root. The same `EVAL_LIMIT=N` smoke-run and resume behavior apply.

## Legacy `GRPO_ablation` audit

| Files | Decision | Reason |
| --- | --- | --- |
| `mapwise_evaluation_exact.py`, `mapverse_evaluation_exact.py` | Implementation moved to `scoring/`; old paths are thin compatibility shims. | Historical Euler jobs still execute these names. |
| `inference_mapwise_trl.py`, `inference_mapwise_trl_e2.py` | Core loading/generation and E2 variant moved to `checkpoint_eval/loaders/`. | Keep until a GPU regression; old Euler jobs and one superseded single-QA diagnostic still use their CLIs. |
| `evaluate_mapverse_predictions.py`, `mapverse_rollout_diagnostic.py`, `run_mapverse_diagnosis.py` | Keep as historical diagnostics, not canonical evaluator. | The old MapVerse exact scorer covers only Boolean, Counting and Single Entity. |
| `prepare_mapverse_full_screening.py`, `merge_mapverse_screening.py` | Archive candidates after checking manually launched jobs. | No current external code references were found, but absence of imports does not prove they were never used. |
| `analyze_*`, `compare_*`, `plot_*`, `summarize_*` | Retain as analysis/report scripts. | They do not define the canonical scoring rule; some are referenced by existing jobs. |

No historical script or result was deleted in this migration. After the new
inference path has been tested on each checkpoint family, obsolete wrappers can
be retired in a separate cleanup; old Euler jobs must then be replaced or
deliberately archived as non-runnable records.
