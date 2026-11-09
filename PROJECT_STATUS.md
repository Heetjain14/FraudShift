# FraudShift — PROJECT STATUS

_Last updated: 2026-11-09 (sandbox session). Only items marked VERIFIED were actually run._

## Current phase
Phase 1 — reliable and fair model experimentation. **Step 1a (foundation) done; Step 1b (fair runner) not started.**

## Done in Phase 1a
- Git initialised; original repository committed and tagged `v0.1-baseline` (branch `main`).
- Work branch: `phase1-experiment-foundation`.
- `baselines/v0.1/artifact_manifest.json`: SHA-256 of 16 v0.1 artifacts/config files. VERIFIED 16/16 match in the sandbox copy.
- `src/fraudshift/experiments/`: `provenance.py`, `registry.py` (immutable runs), `splits.py` (shared chronological split), `legacy_import.py`, `baseline_report.py`, CLI (`python -m fraudshift.experiments --help`).
- 4 legacy runs registered under `experiments/runs/` (not comparable under the fair protocol, by design).
- `docs/baseline/BASELINE_REPORT_v0.1.md` generated from those runs.
- Shared split rule VERIFIED to reproduce the saved GraphSAGE split exactly (414,446 / 88,013 / 88,081 rows; same cutoffs) from the saved timestamps.
- Golden regression tests for the v0.1 metric/threshold code (`tests/test_metrics_regression.py`).
- Fixed `test_api...pytorch_import_is_blocked`: now uses synthetic artifacts; real-artifact variant skips if absent.
- `scripts/check_environment.py` (read-only).

## Tests (sandbox: Python 3.12, sklearn 1.5.1, pandas 2.2.3, NO torch)
- Fresh checkout without `artifacts/`: 39 passed, 4 skipped.
- Skipped: 2 need torch (MLP smoke test, GNN split equivalence), 2 need real artifacts.
- `tests/test_gnn.py` (5 tests) NOT run anywhere yet. **Must be run locally.**

## Not done / limitations
- No model was retrained; no new metrics exist. Raw IEEE-CIS data was never available to the sandbox.
- The script that produced `common_holdout_comparison.json` is still missing.
- Resource usage of the original runs was never recorded (stored as null).
- GPU: README reports a CPU-only PyTorch build; unchanged, needs approval.

## Next steps
1. User runs local checks (see chat).
2. Step 1b: fair runner — one shared split on the full table, common training subset, SGD/MLP/GraphSAGE adapters writing registry runs; synthetic-data tests first.
3. Then ablations: TransactionDT, graph on/off, neighbour strategy, epochs, seeds (needs approval for training).
