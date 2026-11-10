# FraudShift - Project Status

Updated: 2026-11-11 (Asia/Calcutta). Resource optimisation and preparation-only benchmark verified.

## Current phase

Phase 0 and Phase 1a remain complete. Phase 1b comparison runner implementation
and synthetic-only testing are complete for the bounded numeric profile below.
The frozen-plan disk adapter is implemented and synthetically validated. Real-data
training remains unapproved and disabled; the strict RAM launch gate currently fails.
No original model was retrained, no dependencies were installed, and no raw data
or original model artifacts were modified.

## Architecture

- Python package in `src/fraudshift/`: dataset audit, SGD baseline, MLP,
  causal GraphSAGE, scoring, reporting, post-hoc analysis and CLI.
- FastAPI backend in `src/fraudshift/api.py`; React/TypeScript/Vite frontend
  in `frontend/`; Streamlit application in `app.py`.
- Five IEEE-CIS CSVs in `data/raw/ieee_cis/`; existing checkpoints,
  evaluations and graph inference context in `artifacts/`.
- Phase 1a adds a file-based experiment registry, legacy-run provenance,
  baseline manifest, shared chronological split utilities and regression tests.
  Existing training implementations were preserved; a fair comparison runner
  is not implemented yet.

## Protection and integration

- Before any existing project file was changed, backed up all 44,218 files
  (3,544,500,476 source bytes), including `.venv`, frontend dependencies,
  raw data, model artifacts and both large GraphSAGE arrays.
- Backup: `_phase1a_safety_20261109T073201Z/project_before_integration.zip`.
  All archive entries passed CRC verification. Per-file source SHA-256 hashes
  are recorded in that directory's `before_manifest.json`.
- Extracted `fraudshift_phase1a.zip` into the separate staging directory
  `_phase1a_safety_20261109T073201Z/staging/Fraudshift_copy/`.
- Validated archive paths, all 88 Git object hashes, `git fsck --full --strict`,
  a clean staged worktree and the baseline-to-Phase-1a ancestry.
- The local workspace had no Git history. All 38 baseline tracked files matched
  local content after line-ending normalization; there were no conflicts.
- Imported the ZIP's Git history without checkout, reset, force, or replacement
  of datasets/artifacts. Existing local-only files were retained.
- Added 20 Phase 1a files. Appended the README's Phase 1a section while preserving
  every original byte, UTF-8 without BOM encoding and LF line endings.
- Local API tests matched the baseline. Applied the reviewed Phase 1a changes:
  synthetic-artifact blocked-PyTorch coverage, a separate real-artifact test,
  and a shared subprocess helper. Original API coverage remains.
- Repository-local `core.filemode=false` and `core.autocrlf=false` accommodate
  Windows while preserving file contents. The backup/staging directory is
  excluded through `.git/info/exclude`; `.gitignore` is unchanged.
- Git ownership checks for the sandbox account were handled with command-scoped
  `safe.directory` exceptions. No global Git configuration was changed.

## Files integrated

New files (20):

- `PROJECT_STATUS.md`
- `baselines/v0.1/artifact_manifest.json`
- `docs/baseline/BASELINE_REPORT_v0.1.md`
- `scripts/check_environment.py`
- `src/fraudshift/experiments/__init__.py`
- `src/fraudshift/experiments/__main__.py`
- `src/fraudshift/experiments/provenance.py`
- `src/fraudshift/experiments/registry.py`
- `src/fraudshift/experiments/splits.py`
- `src/fraudshift/experiments/legacy_import.py`
- `src/fraudshift/experiments/baseline_report.py`
- `experiments/runs/legacy-v0-1-sgd-logistic/run.json`
- `experiments/runs/legacy-v0-1-mlp/run.json`
- `experiments/runs/legacy-v0-1-graphsage/run.json`
- `experiments/runs/legacy-v0-1-common-holdout-comparison/run.json`
- `tests/test_provenance.py`
- `tests/test_metrics_regression.py`
- `tests/test_splits.py`
- `tests/test_legacy_import.py`
- `tests/test_experiment_registry.py`

Existing files changed: `README.md` (append only), `tests/test_api.py` (reviewed merge).
The imported `PROJECT_STATUS.md` was then updated with these local results.
No model implementation, dependency file, frontend source, raw dataset, saved
artifact or original evaluation report was changed.

## Actual local validation

- Complete suite: **49 passed, 0 failed, 0 errors, 0 skipped**, in **48.51 seconds**.
  This includes all five GraphSAGE tests, new Phase 1a tests and real-artifact tests.
- Two warnings: Starlette's HTTPX TestClient deprecation and SGD convergence on
  a tiny synthetic API fixture. Neither caused a test failure. Existing smoke
  tests fit tiny synthetic models only in temporary directories; original saved
  checkpoints were not retrained or overwritten.
- Test command: `.\.venv\Scripts\python.exe -B -m pytest -p no:cacheprovider
  --junitxml=_phase1a_safety_20261109T073201Z/pytest_results.xml`, with
  `PYTHONDONTWRITEBYTECODE=1`.
- Baseline manifest verification: **16 matched, 0 changed, 0 missing**.
- Preservation check: 67 existing project files checked (excluding dependencies
  and caches); no missing files. Only README and API tests changed.
- All 15 artifact files, all five raw CSVs and the raw-data `.gitkeep` are
  byte-identical to the pre-integration SHA-256 snapshot. This includes
  `gnn_node_features.npy` (892,896,608 bytes) and `gnn_neighbor_indices.npy`
  (17,594,552 bytes), which were absent from the supplied ZIP.
- Shared split check: **MATCH**. Train/validation/holdout counts are
  **414,446 / 88,013 / 88,081**. Training cutoff **10,452,942** and validation
  cutoff **13,179,647** match the saved GraphSAGE report.
- Registry CLI lists all four original legacy records. Their historical metrics
  remain legacy evidence and are not marked comparable under the fair protocol.
- Staging and integrated Git histories pass `git fsck --full --strict`.
  `git diff --check` passes.
- Supporting backup, preservation, integration and test receipts are retained
  under `_phase1a_safety_20261109T073201Z/`, locally excluded from Git.

## Verified Git state

- Active branch: `phase1-experiment-foundation`.
- Imported Phase 1a source commit: `a78e067fa63747d8a770397675febf953b2375ae`.
- The branch also contains a documentation-only local integration status commit.
- `main`: `c0b6f4ef9f1bd1324ac780ef0261f34ab2725876` (original baseline commit).
- Annotated `v0.1-baseline` tag object:
  `7b434b7dc6055d21115e7526e7c7f4bc838faaff`, targeting the baseline commit.
- Baseline is an ancestor of Phase 1a; `main` and baseline tag refs are unchanged.
  The work branch advances only for the documentation commit.
- Only `PROJECT_STATUS.md` is included in the local integration status commit.
  Existing `.vscode/` and `demo_transactions.csv` remain untracked and preserved;
  their hashes were recorded before committing and verified afterward.
  Other imported tracked files match the Phase 1a source commit.

## Environment and remaining limitations

- Python 3.10.11; NumPy 2.2.6; pandas 2.3.3; scikit-learn 1.5.1.
- PyTorch **2.14.1+cpu** imports successfully; CUDA build is absent and
  `torch.cuda.is_available()` is false. The RTX 3050 Laptop GPU has 6 GB VRAM
  according to the Phase 0 `nvidia-smi` inspection, but PyTorch cannot use it.
- Phase 0 saw one Application Control DLL import error; a subsequent import,
  all local tests and the integrated environment check succeeded. No policy or
  environment changes were made.
- `psutil` is absent, so the environment checker does not report RAM totals.
  A read-only Windows `GlobalMemoryStatusEx` call during the pre-Phase-1b review
  measured 15.71 GiB total physical RAM and 1.52 GiB available at that instant.
- The original common-holdout generator was recovered from a local session log
  during the pre-Phase-1b review (see provenance below); it remains absent as
  a standalone repository script. It was archived without being executed.
- Historical runs used differing training regimes and do not establish model
  superiority. The original GraphSAGE run had one epoch. No new research metrics
  were produced; no final holdout tuning was performed.
- No frontend source changed; a frontend build/UI review was outside this
  Phase 1a integration validation.

## Common-holdout provenance investigation (2026-11-09)

- Found the original inline PowerShell/Python command in the local Codex log
  `[REDACTED_WINDOWS_PATH]`,
  line 1914; matching output is at line 1946. The command was submitted at
  2026-10-15 22:03:20 UTC (2026-10-16 03:33:20 Asia/Calcutta).
- Archived exact, unmodified command and extracted Python text in
  `_phase1a_safety_20261109T073201Z/common_holdout_provenance/`, with an
  `evidence.json` recording source locations, timestamps and SHA-256 hashes.
  These are historical text artifacts, not a new implementation; do not execute
  the original command because it writes the original report path.
- Original method: load all three saved checkpoints and existing graph arrays;
  compute full-table chronological holdout indices; read holdout feature rows
  in chunks; stable-sort by TransactionDT; apply each saved preprocessor;
  run saved models on CPU; reuse validation-selected thresholds; write metrics
  with the shared `_metrics` helper. It performs no fitting or threshold tuning.
- Logged holdout metadata (88,081 rows, 3,065 fraud), all three thresholds and
  all 15 headline metric values match the current JSON exactly. Current report
  SHA-256 remains `905119be4d821e48ea54334349413249f36d85d9b6a7284799f443b4f02d776e`.
- The existing `posthoc.py` is a different analysis: sampled SGD/MLP scoring,
  with no GraphSAGE common-holdout report generation.
- Limitation: the original inline code checks counts and timestamp alignment,
  but does not persist/assert TransactionID alignment across GraphSAGE scores
  and tabular rows. No fresh inference or full row-level reproduction was run.
  Phase 1b must persist explicit IDs and join predictions by ID.
- No source was invented, no report regenerated, and no model was trained.

## Pre-implementation plan review (2026-11-09; historical)

The user accepted Phase 1a and requested a Phase 1b plan for approval. The plan
covers explicit shared split IDs, common training rows, preprocessing profiles,
synthetic-first validation, registry records, leakage tests, resource estimates
and separate approval before real-data execution. Phase 1b implementation and
training have not started. No dependency or model artifact changes were made.

Proposed execution is sequential and CPU-only in the current environment.
Available RAM is currently low; a dry-run memory preflight must precede any
approved real-data run. Runtime/RAM budgets are estimates, not measurements of
a runner that does not exist yet. Preserve original artifacts and results.


## Phase 1b implementation and synthetic validation (2026-11-10)

The user approved implementation and synthetic-only testing. Their latest safeguard
prohibits both outer validation AND holdout labels from model/threshold selection.
This overrides the earlier validation-threshold plan. The runner therefore uses
fixed hyperparameters/epochs and a predeclared 0.5 threshold. No internal selection
split is needed; every model fits the same selected training IDs.

### Created and modified files

Created:
- `src/fraudshift/experiments/fair_runner.py`: bounded synthetic generator,
  ID-based split protocol, shared train-only numeric preprocessing, four model
  adapters, causal graph checks, no-neighbour control, ID-keyed prediction
  verification, unique run directories, source snapshots, metrics and registry.
- `configs/fair_synthetic.json`: reproducible two-seed software smoke configuration.
- `tests/test_fair_runner.py`: 16 synthetic test cases including parametrized cases.
- `docs/PHASE1B_RUNNER.md`: protocol, exact PowerShell command, artifacts, label
  isolation, preprocessing/model differences, replay, resource scope and limits.
- Eight new synthetic registry `run.json` records (comparison ID below).

Modified:
- `src/fraudshift/experiments/__main__.py`: lazy `synthetic-compare` subcommand;
  existing experiment commands remain available.
- `src/fraudshift/experiments/registry.py`: native Windows peak working-set
  measurement, without installing psutil; existing registry behaviour preserved.
- `.gitignore`: exclude generated comparison payloads and checkpoint/prediction
  files while keeping registry `run.json` files visible. Existing ignores retained.
- `PROJECT_STATUS.md`: current phase and actual results.

### Actual synthetic experiment

Command (with PYTHONPATH=src and PYTHONDONTWRITEBYTECODE=1):
`python -B -m fraudshift.experiments synthetic-compare --rows 600 --config configs/fair_synthetic.json`

- Comparison ID: `20261109T203206Z-comparison-synthetic-ac96` (UTC identifier).
- Split ID: `fbff7aa7b3802225`.
- 600 generated rows; original training period 420 rows; common 1-in-2 hash
  training subset **222 rows**, validation **90**, holdout **90**.
- Seeds **13 and 29**; four models each: **8 registered synthetic runs**.
- Graph: **1,226 strictly causal edges**; no-neighbour control: **0 edges**.
- Entire CLI process including interpreter startup: **11.83 seconds**.
- Recorded model fit/checkpoint/inference wall time: **0.000-0.047 seconds**
  (coarse Windows timer resolution; excludes report writing/source snapshot).
- Process-lifetime high-water RSS: **351.4-358.9 MiB**, not isolated model peaks.
  Device CPU, **0 MiB training VRAM**. No GPU/environment changes.

Synthetic holdout Average Precision (software verification only):

| Model | Seed 13 | Seed 29 |
|---|---:|---:|
| SGD | 0.898250 | 0.809969 |
| MLP | 0.232570 | 0.295849 |
| GraphSAGE | 0.260272 | 0.465770 |
| GraphSAGE no neighbours | 0.268537 | 0.490736 |

These intentionally tiny, two-epoch neural runs are not optimized. They provide
no evidence of model superiority or real-world fraud detection. No configurations
were changed in response to holdout metrics. Full metrics, slices, predictions,
checkpoints and receipts are retained in `experiments/comparisons/<comparison-id>/`
and `experiments/runs/<comparison-id>-<seed>-<model>/`.

### Tests and safeguards verified

- Complete suite: **65 passed, 0 failed, 0 errors, 0 skipped**, in **39.03 seconds**.
  Includes all 49 pre-existing tests and 16 new synthetic cases.
- Two existing warnings: Starlette/HTTPX TestClient deprecation and SGD convergence
  in the old tiny API fixture. No dependency changes were made.
- Outer-label mutation: flipping validation/holdout labels leaves all four models'
  coefficients/state dictionaries, thresholds, graph, preprocessing and persisted
  predictions unchanged. Evaluation labels enter reporting only.
- Future-feature mutation cannot change training preprocessing or training scores.
- Repeated seeds and shuffled input reproduce predictions byte-for-byte in the
  local environment. Checkpoint reload reproduces scores with saved preprocessing.
- Every model uses the same training TransactionIDs, split hashes and evaluation
  ID sets. Prediction CSVs are reloaded and joined by ID before reporting.
- Duplicate, missing, extra, noninteger prediction IDs and invalid probabilities
  are rejected. Prediction timestamps and split labels are also checked by ID.
- CSV precision failure found during development was fixed using 17-digit output
  and round-trip float parsing; score verification now passes.
- Every graph edge has a strictly earlier timestamp, matching nonmissing key and
  no self connection. Graph constructor accepts metadata only, never label columns.
- No-neighbour predictions remain unchanged when graph keys are removed.
- All-missing and constant features produce finite scores; TransactionDT ablation
  works. Unexpected columns cannot enter the explicit numeric allowlist.
- Output collisions and unsafe IDs are rejected; no baseline output paths are used.
- All eight registry records' artifact hashes and actual source snapshot hashes
  were independently verified after the CLI run.
- Original manifest: **16/16 match, 0 changed, 0 missing** after testing.
- All **21 protected files** (15 artifacts, five raw CSVs and raw `.gitkeep`) match
  pre-integration SHA-256 hashes, including both large GraphSAGE arrays.
- Existing untracked `.vscode/settings.json` and `demo_transactions.csv` match their
  recorded hashes. Baseline tag and prior commits are preserved.
- Verification receipts and JUnit output:
  `_phase1a_safety_20261109T073201Z/phase1b_verification.json`,
  `phase1b_pytest.xml`, and `phase1b_synthetic_cli.json`.

### Remaining limitations and next approval boundary

- Runner entrypoint is deliberately synthetic-only, capped at 5,000 rows; no
  IEEE-CIS model training was executed. Real-data ingestion/scaling needs a
  separate approved implementation review, memory preflight and execution approval.
- Only an explicit numeric profile is implemented. Legacy categorical SGD remains
  unchanged; the optional categorical comparison profile is deferred.
- No threshold optimization, early stopping or hyperparameter search. A future
  calibration protocol must respect the prohibition on outer evaluation labels.
- Earlier evaluation features can provide causal graph context; evaluation labels
  cannot. This differs from a frozen training-history-only inference protocol.
- card1 is a relationship proxy. Synthetic graph comparisons are not research
  evidence; no graph advantage is established.
- Process-lifetime RSS is recorded; isolated per-model memory is not measured.
  Cross-platform/version bitwise reproducibility is not promised.
- Failed runs reserve their unique directories; retry with a new ID. Actual source
  snapshots capture uncommitted implementation bytes alongside parent commit
  `08d614ea04785dbc4fc483cc68089f3cb15a7f78`.
- The user accepted the synthetic implementation and requested its commit.
  It is included in the reviewed Phase 1b synthetic-runner commit. Real-data
  training remains unapproved; preserve original checkpoints/results.


## Accepted Phase 1b review and IEEE-CIS plan (2026-11-10)

- Reviewed implementation, tests, CLI, configuration, documentation and all eight
  synthetic registry records. Source implementation is unchanged from the accepted
  synthetic result. Clarified that synthetic SGD max_iter=100 is an upper bound
  because tol=0.001 allows training-loss convergence stopping; neural epochs are exact.
- A new pre-commit full-suite attempt initially failed during collection with
  WinError 4551 blocking torch/lib/shm.dll. One fresh-process retry, without any
  dependency/environment/security-policy change, passed **65 tests, 2 existing
  warnings, 0 failures/skips in 19.54 seconds**. A working PyTorch import is a
  mandatory launch gate for future approved experiments.
- Registry integrity: **12 records** (four legacy, eight synthetic), **95 referenced
  artifact hashes verified**. The four legacy run.json files are byte-identical
  to the staged Phase 1a originals. Synthetic source snapshots remain intact.
- Original baseline manifest verified again: **16 matched, 0 missing, 0 changed**.
- Existing untracked `.vscode/` and `demo_transactions.csv` are excluded from the
  commit and preserved. Baseline tag and main branch remain unchanged.
- Added `docs/IEEE_CIS_EXECUTION_PLAN.md` and `docs/IEEE_CIS_PLAN_MANIFEST.json`.
  These are PLANNED specifications, not executed experiment records.
- Metadata-only census of train_transaction.csv loaded TransactionID and
  TransactionDT only. No label columns were loaded and no real-data model was fit.
- Saved exact full-training, selected-training, validation and holdout ID arrays
  plus the complete membership CSV under the excluded local directory
  `_phase1a_safety_20261109T073201Z/ieee_cis_execution_plan_v1/`.
- Planned split ID **d5c80af4564cee0e**: **82,692 common training IDs**, **88,013
  validation IDs**, **88,081 holdout IDs**. Full training period has 414,446 rows;
  common subset uses stable TransactionID hash modulo 5 == 0 after splitting.
- Proposed schema freezes **377 numeric columns** (baseline numeric column names
  excluding card1 as a direct feature; no fitted baseline parameters are reused).
  All ID file hashes, column-list hash and raw dataset hash are committed in the
  plan manifest. The proposed graph contains 258,786 selected/evaluation nodes.
- Review found no implemented real-data entrypoint. Synthetic signal input and
  <=5,000-row guard cannot be bypassed for IEEE-CIS. Its whole-frame preprocessing
  can allocate large float64 temporaries; the real adapter needs chunked ingestion,
  memory maps, per-column fit and in-place block transforms. All graph/feature rows
  must join the frozen ID map, not implicit CSV positions.
- Proposed future trial: seeds 13/29, four models sequentially; exact 50 SGD passes,
  two neural epochs, fixed 0.5 thresholds, no use of outer evaluation labels for
  fitting or selection. GraphSAGE control has empty edges with matching architecture.
- Current Windows memory check: **15.71 GiB total, 2.01 GiB available**. Proposed
  launch gates are >=4 GiB available RAM, >=5 GiB free disk and successful torch
  import. Proposed worker budget 1-2 GiB RAM, zero training VRAM; CPU runtime
  5-30 minutes per seed is an unbenchmarked planning allowance.
- Adapter changes, synthetic verification and launch-readiness review must precede
  any real-data execution. No real-data training, new dependencies, PyTorch changes,
  original-artifact writes or active-model replacement are authorized by this plan.


## Frozen-plan disk adapter (2026-11-10; implementation approved, training NOT approved)

Implemented `disk_adapter.py`, `disk_worker.py`, and `adapter_validation.py` under
`src/fraudshift/experiments/`, with `tests/test_disk_adapter.py`,
`docs/DISK_ADAPTER.md` and `docs/EXECUTION_READINESS.md`. Updated `.gitignore` only
for new worker payload/state files; registry records remain visible. No existing
model implementation, frozen policy/manifest, raw CSV, baseline artifact, legacy
record or dependency was modified.

- Real preparation pins the exact committed frozen manifest SHA-256, verifies all
  ID/member/feature hashes and the source fingerprint. The strict 4 GiB RAM/5 GiB
  disk/PyTorch-import gates cannot be bypassed with synthetic test probes.
- CSV data are ingested in <=10,000-row chunks into float32 memory maps through
  explicit ID-to-row mappings. Every pass checks complete raw IDs and timestamps;
  feature columns follow the frozen order. Only selected training labels are parsed
  numerically or persisted; outer labels are not available to worker fitting.
- Per-column medians/means/scales fit only selected training IDs; transformation
  uses bounded column blocks. Graph construction uses nonmissing keys and strictly
  earlier timestamps with tied-time groups committed together. The sealed bundle
  validates every edge, ID split digest, array shape/type and artifact hash.
- Separate sequential subprocesses perform fixed 50-pass SGD or two-epoch neural
  training and batched scoring. The same read-only IDs/features/preprocessing apply
  to all four models; GraphSAGE no-neighbour has empty CSR arrays. Checkpoints are
  reloaded and predictions compared; persisted scores are ID/time/split/alert checked.
- Worker execution currently refuses real-data bundles; no real training activation
  flag exists. All adapter executions in this task used generated synthetic data.
- Failed/interrupted preparation or workers preserve their directories/logs and
  cannot be accepted as complete. Hard-kill, soft interruption, resource abort,
  output collision, corruption and new-ID restart recovery are tested. Transient
  Windows state-file rename locks have a six-attempt bounded retry; persistent
  errors still fail closed. No training is silently retried.

Actual validation:

- Final complete suite: **93 passed, 0 failed/errors/skipped in 75.53 seconds**.
  Includes all 65 previous cases and 28 new adapter cases. The two existing API
  warnings remain (Starlette/HTTPX deprecation and tiny SGD fixture convergence).
- Full synthetic CLI completed **8 isolated workers** (four models x seeds 13/29):
  320 input rows, **51 train / 48 validation / 48 holdout**, 147 selected graph nodes,
  **338 causal edges**, no-neighbour edge count 0.
- Successful bundle: `20261110T165857Z-adapter-synthetic-031f` under
  `experiments/comparisons/`. Wall time **41.62 seconds**; worker peak RSS
  **350.7-356.4 MiB**, zero training VRAM. All checkpoint reloads/alignment passed.
- An earlier standalone attempt, `20261110T165809Z-adapter-synthetic-d11e`, failed
  on a Windows/OneDrive state-file lock. It remains FAILED with its log, and no run
  from it was published. The successful retry used a fresh ID after the bounded
  status-rename fix; no partial optimizer/cache was resumed or overwritten.
- Registry now has **20 records** (four legacy, 16 synthetic); **143 referenced
  artifact hashes verified**, including all new worker completion/prediction files.
- Original **16/16 baseline hashes match**, all **21 protected files** match their
  pre-integration hashes (15 artifacts, five raw CSVs and raw .gitkeep), four legacy
  records remain byte-identical, and all frozen ID/member/feature hashes match.
- Existing untracked `.vscode/settings.json` and `demo_transactions.csv` are unchanged.
- Frozen manifest SHA-256 remains
  `4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f`.

Execution readiness is **NOT READY FOR REAL-DATA LAUNCH**:

- Fresh PyTorch import passes (2.14.1+cpu), free disk approximately 230.24 GiB.
- Available RAM measured **1.37 GiB**, below the unchanged **4 GiB** launch gate.
- Real training is unapproved and disabled. Future activation must be separately
  reviewed, with actual launch preflight and independent reporting; do not remove
  the synthetic guard alone. Real-width/scale memory and runtime remain estimates.
- No IEEE-CIS feature cache or model training was executed. No original artifacts
  were overwritten and no environment changes were made.
- Evidence: `reports/generated/disk_adapter_readiness.json`,
  `_phase1a_safety_20261109T073201Z/disk_adapter_final_pytest.xml`, and the preserved
  synthetic comparison/run directories. Code changes remain uncommitted for review.
- Stop here; await approval before any real-data training.


## Adapter code review and commit (2026-11-11)

Reviewed all adapter/worker code, documentation, memory/disk lifetimes, ID/time
alignment, chronological graph checks and failure recovery. No IEEE-CIS preparation
or training was run. Frozen policies and all existing artifacts remain unchanged.

Fixed before committing:
- Explicit memory-map and CSV-reader closure on success/errors, including retained
  tracebacks; release raw/normalized maps before graph work.
- Chunked prediction validation rather than whole-table DataFrame/set copies.
- New v2 caches seal exact frozen membership bytes and validate every selected
  ID/time/split tuple; re-sealed semantic mapping mistakes fail verification.
- VERIFYING state precedes COMPLETE, so failed post-write checks cannot publish
  successful model completion. Historical v1 bundles/records are not modified.
- Avoid a temporary deque allocation on each repeated graph key.

Actual results:
- **99 tests passed**, no failures/errors/skips, **79.30 seconds**, two existing API
  warnings. Includes 34 adapter tests and all 65 previous cases.
- Bounded 377-column synthetic ingestion/transform fixture passed. Memory maps close
  before graph work and on interruption; duplicate IDs across prediction chunks,
  semantic timestamp/ID corruption and failed completion publication are tested.
- Frozen manifest SHA-256, all frozen ID/member/feature hashes and original **16/16
  baseline hashes match**. All **21 protected files**, four legacy records and
  pre-existing untracked files match their snapshots.
- Registry remains **20 records**, **143 referenced artifact hashes verified**;
  historical v1 cache/prediction readers remain compatible.
- Current preflight: **2.31 GiB available RAM**, **230.69 GiB free disk**;
  PyTorch import status: **True**. The RAM minimum remains 4 GiB.
- Scale estimates: about 0.8 GiB retained cache storage per late-failed/completed
  attempt, plus worker predictions; about 20 GiB repeated integrity reads for an
  eight-worker trial before extra audits. These are estimates, not real-data runs.
- Whole-scale RSS/runtime, boundary-only resource checks, OneDrive locks and anonymous
  feature timing remain limitations. No automatic deletion or optimizer resume.
- Reviewed implementation/tests/docs and the eight previously verified synthetic
  run records are included in the adapter commit. Frozen plan documents/manifest,
  raw data, models, baseline artifacts and legacy run records are excluded.
- Evidence: reports/generated/adapter_review_20261111.json and
  _phase1a_safety_20261109T073201Z/adapter_review_20261111_pytest.xml.

Launch remains NOT READY: real-data training is disabled and unapproved; repeat
strict resource/import checks in any future launch context. Stop after this review.


## Resource optimisation and preparation-only benchmark (2026-11-11)

Continued from a8b975b. Implemented compact v3 cache storage and verified reference
reuse without altering frozen data/model policies. No IEEE-CIS preparation, real
experiment execution or model-training benchmark was run. No dependencies changed.

Files: modified disk_adapter.py and its synthetic tests; created cache_reuse.py,
preparation_benchmark.py, tests/test_cache_resources.py, RESOURCE_OPTIMISATION.md and
two separately preserved benchmark-result JSON files. Updated adapter/readiness
documentation and this status file. No worker activation or policy changes.

- The former two dense maps account for about 744 MiB at the frozen dimensions.
  Compact preparation now fits statistics first, transforms only new scratch in
  place, and promotes its closed file without overwriting a target. An estimated
  372 MiB dense file is saved per unique cache; real-size retained cache falls from
  roughly 0.8 GiB to roughly 0.4 GiB plus model predictions (estimate only).
- Reuse reserves a new small reference to a canonical READY cache, not a duplicate
  feature/graph payload. Exact plan, source dataset fingerprint, frozen ID/schema
  files, complete SHA-256 cache inventory and semantics are checked. Every use
  rehashes retained bytes, including same-size/same-timestamp tampering tests.
- Duplicate membership/column-list reads within one verification pass are removed
  by using that pass's already-verified inventory hashes. No metadata-only positive
  trust cache, OS-policy changes, historical cleanup or reference garbage collector.
- Partial in-place normalization is never READY; recovery remains full restart under
  a new ID. Historical v1/v2/v3 caches and registry artifacts remain readable/unchanged.

Controlled final benchmark: 20261110T201257Z-prepbench-synthetic-24cf (UTC ID).
Generated 5,000 rows x 377 columns, selected 694 train + 750 validation + 750 holdout.
Separate processes; **zero models trained/scored by the benchmark**.
- Retained layout: 3.459387 s prepare, 97.9 MiB peak RSS, 6.802 MiB peak/final logical bytes.
- Compact in-place: 3.527888 s prepare, 97.8 MiB peak RSS, 3.647 MiB peak/final logical bytes.
- Verified reuse: 2.000913 s creation, 76.8 MiB peak RSS, 508 logical bytes per new reference.
- Features match bit-for-bit across all modes and the earlier preserved benchmark
  20261110T200717Z-prepbench-synthetic-8521. About 46% peak/retained storage reduction
  measured; no material small-fixture retained-vs-compact RSS change is claimed.
- Fresh verification hashes 7,132,223 bytes retained vs 3,823,428 compact; reuse
  verification hashes 3,830,210 bytes including its control receipts.
- Logical bytes are file lengths, not allocated clusters; shared input is excluded
  per cache and reported separately. Preparation RSS excludes the torch-probe child.
  Single ordered trials include startup/cache effects; no real throughput claim.

Verification: **108 tests passed**, no failures/errors/skips, **115.28 seconds**,
two existing API warnings. Includes all 99 prior cases and nine new resource/cache
cases; the full suite includes its existing synthetic model smoke fits. Original
**16/16 baseline hashes**, all **21 protected files**, frozen manifest/ID/feature
hashes, four legacy records and all **143 artifacts in the unchanged 20-record
registry** verify. Existing untracked files remain unchanged.

Latest strict real preflight: 3.03 GiB available RAM (minimum remains 4 GiB),
224.08 GiB free disk (minimum remains 5 GiB), PyTorch import succeeds on 2.14.1+cpu.
Launch is still NOT READY: real training is unapproved/disabled, full-scale memory
and runtime unmeasured, resource checks boundary-based, canonical-cache lifecycle
and any real launch integration require review. Commit includes only verified
implementation/tests/docs/benchmark evidence; no original artifacts or frozen
policy documents. Stop after reporting this milestone.
