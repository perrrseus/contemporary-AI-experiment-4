# Contemporary AI — Experiment 4

## Project Overview

German-to-English neural machine translation on Multi30k: plain Seq2Seq GRU, GRU with source attention, and a Transformer implemented from attention primitives. Ten formal training runs and the subsequent validation/test evaluation are complete. This repository includes source, configurations, tests, lightweight results, figures and historical technical audits. No training or evaluation was rerun for publication.

## Project Structure

| Directory | Contents |
|---|---|
| [code/](code/) | Models, data processing, training, checkpoint/resume, decoding, scoring and analysis |
| [code/configs/](code/configs/) | Model defaults and ten-run experiment design |
| [code/tests/](code/tests/) | Synthetic/mock engineering tests |
| [scripts/](scripts/) | Automated sequential experiment launcher |
| [runs/](runs/) | Ten runs: configurations, epoch metrics and parameter counts only |
| [outputs/suite/](outputs/suite/) | Ten-run final summaries |
| [outputs/engineering/](outputs/engineering/) | Acceptance records, environment, recovery and result analysis |
| [outputs/final_evaluation/](outputs/final_evaluation/) | Protocols, Greedy/Beam metrics, report materials, translation cases and visualizations |

Read [publication boundaries](PUBLICATION_NOTES.md) and the [file/hash manifest](PUBLICATION_MANIFEST.json). Original local files remain untouched; public evidence copies redact machine paths. Historical hashes refer to the original evidence. Datasets, full predictions and model weights are intentionally excluded.

## Models

### GRU

Single-layer encoder/decoder, embedding size 256, hidden size 512; 7,744,593 parameters.

### GRU with Attention

Scaled dot-product attention over encoder outputs with source padding masks and context projection; 7,875,665 parameters, 131,072 more than GRU.

### Transformer

Custom [multi-head attention](code/models/attention.py) and [Transformer](code/models/transformer.py): model dimension 256, four heads, two encoder and two decoder layers, FFN dimension 512, sinusoidal positions, residual connections and post-layer normalization. Includes encoder self-attention, causal decoder self-attention and cross-attention. 7,884,625 parameters. Inference recomputes prefixes without a KV cache.

## Experimental Design

Multi30k uses the original 29,000/1,014/1,000 train/validation/test split. Dataset revision: `4589883f3d09d4ef6361784e03f0ead219836469`. NFC/whitespace normalization, Moses tokenization, case and punctuation preservation; vocabulary is built from training data only with minimum frequency 2 (German 8,025; English 6,225). PAD/UNK/BOS/EOS are 0/1/2/3. Original English references are retained for scoring.

The [experiment matrix](code/configs/experiments.yaml) uses seed 42 for configuration selection and seed 2026 for replication. G1/G2 compare GRU learning rates, G3 changes dropout at the selected learning rate; T1/T2/T3 do the analogous Transformer search. A1 inherits the best GRU configuration. G4/T4/A2 repeat the selected settings with seed 2026. Selection uses validation only.

Common settings: batch 64, Adam (0.9, 0.999), epsilon 1e-8, weight decay 0, FP32, gradient clipping 1, teacher forcing 1, no scheduler, maximum 30 epochs, minimum 10 epochs and patience 5. Best checkpoint: highest validation Greedy BLEU-4, then lower validation cross-entropy, then earlier epoch. Search budgets and learning rates differ across architectures, so comparisons do not isolate a pure architecture effect.

## Training and Resume

Commands below are instructions for a fresh reproduction, not actions performed during publication. Archive the distributed `runs/` and `outputs/` outside the checkout before starting fresh runs: they contain historical evidence, not resumable checkpoints. A new run refuses to overwrite a nonempty directory.

```powershell
python scripts/run_all_experiments.py
python scripts/run_all_experiments.py --resume
```

Single-run examples:

```powershell
python code/train.py --model gru --run-name lr1e-3_drop0.2_seed42 --mode new
python code/train.py --model gru --run-name lr1e-3_drop0.2_seed42 --mode resume
python code/progress.py --run runs/gru/lr1e-3_drop0.2_seed42
```

Ctrl+C requests a safe checkpoint after an optimizer update. Resume preserves RNG state, sample order, batch cursor, optimizer and committed history, and checks data/configuration/runtime compatibility. Atomic writes, previous-state backups and suite/run locks support recovery. `latest.pt` resumes training; `best.pt` is for evaluation. Neither is distributed here.

## Evaluation

### Greedy Decoding

Beam width 1 provides the main model comparison. Final test evaluation uses frozen validation-selected checkpoints, an 80-token limit, EOS termination, prohibited PAD/BOS generation and allowed UNK.

### Beam Search

Widths 3 and 5 use the same seed-42 weights as Greedy. Length penalty is `((5 + L) / 6)^0.6`, where L includes EOS but excludes BOS. The final evaluation used the preserved [equivalent strict-bound implementation](outputs/final_evaluation/decode_equivalent_candidate.py); see the [equivalence review](outputs/final_evaluation/BEAM_EQUIVALENCE_REVIEW.md). The reference implementation remains in `code/decode.py`. Historical comparison evidence includes a disclosed traversal-assertion failure, not an undisclosed claim that every old test passed.

### BLEU-4

Corpus SacreBLEU 2.6.0: tokenizer 13a, case-sensitive, exponential smoothing, effective_order=False, scale 0–100. Additional reported metrics are BLEU-1/2, mean sentence ROUGE-L F1 (no stemming), and BERTScore F1 using `microsoft/deberta-large-mnli`, revision `7296194b9009373def4f7c5dad292651e4b5cf4e`, default layer 18, batch 64, idf=False and rescale=False.

For newly trained weights, evaluate validation first and freeze a new protocol; archived protocols bind original checkpoint hashes. Example validation command:

```powershell
python code/evaluate.py run --checkpoint runs/gru/lr1e-3_drop0.2_seed42/best.pt --split validation --beam-width 1 --skip-bertscore --output outputs/new_validation/gru_b1
python code/evaluate.py freeze --help
python code/evaluate.py run --help
```

Run all predeclared validation widths/models, freeze with `--validation-results`, and supply the new `--protocol` for test runs. Prepare BERTScore resources with `python code/scripts/prepare_bertscore.py`. Historical execution scripts and protocols are included for audit; they require omitted data/weights and their original fingerprints.

## Results Summary

### Ten formal runs: validation results

Source: [suite summary](outputs/suite/suite_summary.csv), per-epoch `runs/**/metrics.csv`, and [final training analysis](outputs/engineering/final_results_analysis.md). These are validation scores, not test scores.

| ID | Model | LR | Dropout | Seed | Best epoch | Validation BLEU-4 |
|---|---|---|---|---|---|---|
| G1 | gru | 0.001 | 0.2 | 42 | 19 | 18.2243 |
| G2 | gru | 0.0003 | 0.2 | 42 | 29 | 17.2715 |
| G3 | gru | 0.001 | 0.3 | 42 | 10 | 17.4001 |
| T1 | transformer | 0.0003 | 0.2 | 42 | 25 | 37.2991 |
| T2 | transformer | 0.0001 | 0.2 | 42 | 30 | 35.9460 |
| T3 | transformer | 0.0003 | 0.3 | 42 | 30 | 36.3763 |
| A1 | gru_attention | 0.001 | 0.2 | 42 | 13 | 32.6723 |
| G4 | gru | 0.001 | 0.2 | 2026 | 22 | 19.4465 |
| T4 | transformer | 0.0003 | 0.2 | 2026 | 17 | 36.7877 |
| A2 | gru_attention | 0.001 | 0.2 | 2026 | 13 | 32.6248 |

### Final test results: Greedy

Source: [Greedy comparison](outputs/final_evaluation/metrics/greedy_comparison.csv); all conditions use the same 1,000 test examples.

| Model | Seed | BLEU-4 | ROUGE-L | BERTScore F1 |
|---|---|---|---|---|
| gru | 42 | 18.3961 | 0.4752 | 0.7347 |
| gru_attention | 42 | 33.3178 | 0.6321 | 0.8123 |
| transformer | 42 | 37.5432 | 0.6615 | 0.8429 |
| gru | 2026 | 20.1367 | 0.4939 | 0.7428 |
| gru_attention | 2026 | 32.8259 | 0.6270 | 0.8074 |
| transformer | 2026 | 37.0900 | 0.6602 | 0.8389 |

Transformer leads Attention GRU and plain GRU for both observed seeds under this configuration budget. Two seeds do not establish statistical significance or universal stability. Full [seed summaries](outputs/final_evaluation/metrics/seed_comparison.csv) retain means, ranges and population standard deviations.

### Final test results: Beam Search, seed 42

Source: [Beam comparison](outputs/final_evaluation/metrics/beam_comparison.csv).

| Model | Width | Test BLEU-4 |
|---|---|---|
| gru | 1 | 18.3961 |
| gru | 3 | 20.2157 |
| gru | 5 | 20.2527 |
| gru_attention | 1 | 33.3178 |
| gru_attention | 3 | 34.9022 |
| gru_attention | 5 | 35.3244 |
| transformer | 1 | 37.5432 |
| transformer | 3 | 37.9172 |
| transformer | 5 | 38.0298 |

Beam improved BLEU-4 for these fixed conditions; gains were smaller for Transformer. Wider beams are not guaranteed to improve other tasks. Timing is observational: A1 has substantial repetition variability, and G1 Beam3 uses an explicitly documented replacement timing after a sleep interruption. The original measurements remain archived. Do not interpret the 23.53x observed A1 Beam5/Greedy ratio as a stable algorithmic multiplier. T2 training elapsed also includes a historical sleep event and is not pure computation time.

![Audited Beam comparison](outputs/final_evaluation/visualizations/beam_comparison_audited.png)

## Attention Visualization

Successful example `test:203` associates rope with Seil (approximately 0.913); failed example `test:25` associates microphone with Schwamm (approximately 0.899). Concentrated attention does not prove translation correctness. Axes include EOS and exclude PAD.

![Attention success](outputs/final_evaluation/visualizations/attention_heatmap_success.png)
![Attention failure](outputs/final_evaluation/visualizations/attention_heatmap_failure.png)

See [30 translation cases](outputs/final_evaluation/translation_cases.csv), [case review](outputs/final_evaluation/examples/case_review.json), [report materials](outputs/final_evaluation/REPORT_MATERIALS.md) and [technical audit](outputs/final_evaluation/FINAL_TECHNICAL_AUDIT.md). The final audit is PASS WITH MINOR ISSUES, principally performance interpretation and statistical scope. Report materials are not a completed eight-page course report.

## Environment and Dependencies

Recorded environment: Windows, Python 3.13.2, PyTorch 2.11.0+cu128, CUDA 12.8, RTX 4060 Laptop GPU. [Direct dependencies](requirements.txt), [GPU lock file](requirements-lock.txt), [environment versions](outputs/engineering/environment_versions.json) and [environment report](outputs/engineering/environment_report.md) preserve the actual versions. Linux/WSL commands are provided by the project but were not experimentally validated.

## Reproduction Instructions

1. Clone the repository and preserve its evidence directories before creating fresh runs.
2. Create an isolated environment. On Windows, `powershell -ExecutionPolicy Bypass -File code/scripts/setup_gpu.ps1` creates `.venv-gpu` and installs the pinned GPU dependencies; activate it with `.\.venv-gpu\Scripts\Activate.ps1`. On another platform install the matching PyTorch build and `pip install -r requirements.txt` in a new environment.
3. Obtain the dataset yourself under its applicable terms: `python code/data.py prepare --revision 4589883f3d09d4ef6361784e03f0ead219836469 --output data/processed`. Inspect using `python code/data.py inspect --data data/processed`.
4. Check the environment with `python code/preflight.py --data data/processed`. Engineering tests can be invoked with `python -m pytest -q`; these use synthetic/mock inputs. Historical [acceptance output](outputs/engineering/final_acceptance_pytest.txt) records 143 passed and 27 subtests passed; it was not rerun for this release.
5. Run the ten-experiment scheduler, or use the single-run commands above. Retain fresh checkpoints locally and resume with the original device/runtime/configuration.
6. Prepare scoring resources, run validation, freeze new evaluation protocols and then evaluate the declared test conditions. Use `code/analyze.py` for curves, length groups, cases and heatmaps. Never select configurations using test scores.

The publication preserves existing conclusions and values. It does not claim bitwise reproducibility across hardware or provide excluded weights/data. Additional engineering context: [final acceptance](outputs/engineering/final_acceptance.md), [additional experiment recommendation](outputs/engineering/additional_experiment_recommendation.md), [materials inventory](outputs/final_evaluation/MATERIALS_FILES.md).
