# FraudShift - Project Status

Updated: 2026-11-09 (Asia/Calcutta). Local Phase 1a integration verified.

## Current phase

Phase 0 inspection and Phase 1a integration are complete. Phase 1b has NOT started.
Proceeding to Phase 1b requires a separate user instruction. No original model was
retrained, no dependencies were installed, and no raw data or model artifacts were
modified during integration.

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

## Next steps (not started)

The user accepted Phase 1a and requested a Phase 1b plan for approval. The plan
covers explicit shared split IDs, common training rows, preprocessing profiles,
synthetic-first validation, registry records, leakage tests, resource estimates
and separate approval before real-data execution. Phase 1b implementation and
training have not started. No dependency or model artifact changes were made.

Proposed execution is sequential and CPU-only in the current environment.
Available RAM is currently low; a dry-run memory preflight must precede any
approved real-data run. Runtime/RAM budgets are estimates, not measurements of
a runner that does not exist yet. Preserve original artifacts and results.
