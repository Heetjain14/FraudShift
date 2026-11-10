# IEEE-CIS controlled experiment execution plan v1

Prepared 2026-11-10 (Asia/Calcutta). **PLANNED, NOT EXECUTED.**
Approval is required before implementing the real-data adapter and before training.
The accepted Phase 1b entrypoint remains synthetic-only. Do not remove its guard or
point legacy training commands at existing artifacts to execute this plan.

## Exact data and transaction IDs

Only `data/raw/ieee_cis/train_transaction.csv` supplies training/evaluation data.
Competition test CSVs and identity CSVs are not inputs to this first comparison.
All five raw CSVs remain untouched. Dataset fingerprint:

`3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642`

The metadata-only preparation parsed TransactionID and TransactionDT, not labels.
The committed `docs/IEEE_CIS_PLAN_MANIFEST.json` records the source fingerprint,
exact ID-file hashes, feature-list hash, cutoffs, counts and split ID. Full ID
lists and the 590,540-row membership CSV are retained locally under
`_phase1a_safety_20261109T073201Z/ieee_cis_execution_plan_v1/`.

| Set | Exact definition | Rows | Local explicit ID file |
|---|---|---:|---|
| Full training period | TransactionDT <= 10,452,942 | 414,446 | `train_full_ids.npy` |
| Common training subset | Full training period AND pandas stable TransactionID hash modulo 5 == 0 | 82,692 | `train_ids.npy` |
| Validation | 10,452,942 < TransactionDT <= 13,179,647 | 88,013 | `validation_ids.npy` |
| Holdout | TransactionDT > 13,179,647 | 88,081 | `holdout_ids.npy` |

Split ID: **`d5c80af4564cee0e`**. Membership uses the full table's 70%/15%/15%
distinct-timestamp rule, before sampling; equal timestamps stay together. The
sampled training IDs are noncontiguous, so endpoints are not a substitute for the
explicit ID file. All four models and both seeds use these exact same sets.

Sorted int64 ID-content hashes (existing split protocol):

- Train: `f7f754d37e7eec77e74dd7c004aec78b5b43f9105a2fd3e6db246c70d4f6b442`
- Validation: `86962f0e34e30d630c18ab4b4223c20fb10203e1572959045ccae0d3cc8313cb`
- Holdout: `9320c363bf3892330832a18cd42493afae2c1c7c77848776fbf6ffcdec994945`

Reject missing/duplicate IDs, changed dataset fingerprints, failed ID hashes or
time-cutoff mismatches. Do not silently resample, drop rows or regenerate splits.

## Features and preprocessing

Primary comparison: **377 frozen numeric transaction columns**, explicitly listed
in local `feature_columns.json`; SHA-256:
`14d8728f7178c66b804cf6a99087d7a5e0354ac604288975d0ad9ffa0b26973b`.
Use the baseline GNN's numeric column names only, removing card1 as a direct
feature. Do not reuse any fitted baseline preprocessing parameters or graph arrays.
The list is checked against the actual CSV header and excludes TransactionID,
isFraud and card1. TransactionDT remains a numeric input in this declared initial
profile. No synthetic `signal` feature is created or inferred for real data.

All models receive the same float32 array in the same saved column order. Fit
finite-value medians, means and scales on the 82,692 selected training IDs only.
All-missing training columns use 0; constant columns use scale 1. Impute/scale
validation and holdout with those fixed parameters. No full-data imputation,
feature selection, categorical inference or label-derived graph features.

The dataset's anonymous features are used as supplied; their true event-time
availability cannot be independently established from this local prototype. This
limits real-world leakage claims. Schema and timing assumptions must be reported.
The legacy categorical SGD pipeline is preserved and is outside this numeric trial.

## Fixed models, durations and labels

Run seeds **13 and 29**, four models per seed, sequentially on CPU. Do not choose
a winning seed/model/configuration based on validation or holdout outcomes.

| Model | Predeclared training settings |
|---|---|
| SGD | Logistic loss; balanced class weights; alpha 0.0001; exactly 50 passes; no convergence early stopping (`tol=None`) |
| MLP | Existing architecture, hidden width 16; exactly 2 epochs; batch 64; AdamW lr 0.001, weight decay 0.01; dropout 0.15 |
| GraphSAGE | Existing two-layer architecture, hidden width 16; exactly 2 epochs; batch 64; AdamW lr 0.001, weight decay 0.01; dropout 0.15; max neighbours 4, fanout 2 |
| GraphSAGE no-neighbour control | Same architecture, seed, initialization, optimizer, loss, training order and duration; empty CSR edges for both fit and inference |

Threshold **0.5 for every model**, fixed before training. No threshold fitting,
early stopping or hyperparameter search. Class weights use selected training
labels only. SGD balanced-weight normalization and neural positive-class BCE
normalization differ and must be recorded. These settings define a controlled
initial experiment, not optimized models or an equal-compute benchmark.

Outer validation and holdout labels are withheld from training/preprocessing/
graph APIs and all selection logic. Save and verify predictions for all planned
runs before an independent reporting phase joins evaluation labels. Never feed
reported results back into tuning against the same holdout. The historical
holdout has already been published, so it is not a pristine external test set.

## Graph construction and row alignment

Build a new graph over **258,786 nodes**: selected training rows plus all validation
and holdout rows. Excluded training rows provide no context. `card1` exact values
are relationship proxies, not verified customer IDs. Missing keys create no edges.

The visibility protocol permits strictly earlier validation/holdout features as
context, never their labels. Every first- and second-hop edge must satisfy
`source_time < target_time`, with no self or tied-time edges and matching keys.
Use one explicit graph-row-to-TransactionID map. No graph node is aligned solely
by CSV row position. Stable key dtype/missing-value handling must hold across chunks.

Every CSV pass verifies IDs and timestamps against the frozen metadata. Predictions
include ID, timestamp, split, score and alert; reload and join by ID before reporting.
Reject extra/missing/duplicate IDs, changed split membership and nonfinite scores.
Verify checkpoint reload with the saved preprocessing and graph mapping.

## Required adapter work and review findings

No real-data adapter currently exists. Before training, implement and test:

1. Chunked ingestion (`usecols`, fixed dtypes, chunks of 10,000) into new disk-backed
   float32 arrays indexed by the frozen ID map. Never load the entire wide CSV into
   pandas and never introduce the synthetic-data marker as a bypass.
2. Per-column training-only preprocessing and in-place block transformation. The
   synthetic `np.where`/list arithmetic can create full float64 temporaries; replace
   that path for real data instead of simply lifting the 5,000-row limit.
3. Streamed SGD `partial_fit` or an equivalent memory-bounded implementation with
   50 exact deterministic passes, explicit precomputed training-only class weights,
   and saved resolved estimator parameters. Synthetic SGD currently uses a
   convergence tolerance, so its max_iter is only an upper bound.
4. Batched inference for all adapters, including SGD. Run models in separate worker
   processes to release memory and obtain per-worker peak RSS. Share read-only
   feature/graph maps; never carry a previous model's live tensors into the next run.
5. Exclusive output-directory reservation, fail-closed completion records, artifact
   hash verification and a report that enforces matching split AND feature/graph
   protocol IDs. The legacy registry comparison formatter alone is not a protocol
   compatibility validator; its sequential writer is not a concurrent registry.
6. Synthetic regression tests for chunk reordering, schema/dtype changes, label
   isolation, every graph hop, no-neighbour invariance, streamed-vs-batch transforms,
   saved-ID alignment, memory aborts and no-overwrite behaviour; then the full suite.

Report the results of that adapter validation before a real-data launch. Do not
change legacy training behaviour or mark planned runs as completed experiments.

## Runtime, memory and launch gates

Current environment remains CPU-only PyTorch 2.14.1+cpu; no CUDA installation is
proposed. Windows reported **15.71 GiB physical RAM, 2.01 GiB available** at review.
An intermittent WinError 4551 PyTorch DLL block reappeared during pre-commit testing;
a successful import in the actual launch context is mandatory. Do not alter security
policy or reinstall PyTorch as part of this plan.

The selected raw numeric matrix is **372.17 MiB**. Allow approximately twice that
on disk if retaining raw and normalized maps, plus graph, source snapshot,
checkpoints and eight prediction tables. Require **at least 5 GiB free disk**.
With the required adapter changes, provision **1-2 GiB peak RAM per worker** and
**at least 4 GiB available system RAM before launch**. Pause/abort safely if available
RAM falls below 2 GiB or worker RSS exceeds the approved 2 GiB cap. These are
conservative proposed gates, not measurements of an unimplemented adapter.

Use one CPU thread per worker, one worker at a time, zero training VRAM. Budget
**5-30 minutes per seed**, approximately **10-60 minutes for all eight runs**, plus
metadata/cache preparation and reporting. These are unbenchmarked estimates; the
historical GNN report recorded 84.64 seconds under different data/settings, and
synthetic timings do not extrapolate reliably. After approval, report actual
resource measurements; stop rather than silently reduce data, epochs or models.

## Outputs, preservation and rollback

- New comparison directory: `experiments/comparisons/<unique-ieee-id>/` containing
  approved configuration, dataset and split manifests, exact feature list,
  ID maps, new memory-mapped features, new graph, actual source snapshot, environment,
  logs, resource receipts and completion summary.
- New model directories: `experiments/runs/<unique-ieee-id>-<seed>-<model>/` containing
  new checkpoints, ID-keyed predictions, alignment receipts and registry records.
- Never write to `artifacts/`, raw CSVs, legacy run directories or the historical
  `common_holdout_comparison.json`. Never reuse existing model/graph preprocessing.
- Verify the original 16 baseline hashes, all raw CSV hashes and four legacy records
  before and after the approved experiment. Preserve the verified synthetic run
  records, payloads, baseline tag and current application defaults.
- Retain the verified 3.54 GB pre-integration backup and create a source/config
  snapshot for each new experiment. Source commits and source-content hashes are
  recorded. No model becomes active automatically.
- On failure, stop the worker and mark that new run incomplete/failed; preserve its
  diagnostics. Restart under a new ID. No deletion, reset, model replacement or
  artifact restoration is required because original locations were never changed.

## Approval boundary

This document proposes the adapter changes and the first sampled eight-run trial.
It does not authorize training. Await user approval, validate the new adapter on
synthetic data, recheck resources and present launch readiness. Full-data training,
new profiles, extended epochs and further ablations require separate approval.
