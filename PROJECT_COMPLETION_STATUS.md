# FraudShift completion status

Updated 2026-11-24 (Asia/Calcutta). This is the current status; PROJECT_STATUS.md
and prior reports retain historical evidence. No model superiority is established.

## Implementation audit before development

| Component | Classification | Evidence and remaining work |
|---|---|---|
| Dataset audit and legacy preprocessing | COMPLETE AND VERIFIED | audit.py, baseline.py and existing audit/baseline tests; historical receipts in PROJECT_STATUS.md. Current rerun pending. |
| SGD baseline | COMPLETE AND VERIFIED | Saved checkpoint/evaluation, baseline manifest and metric regression tests. Historical training differs from neural models; not a fair final comparison. |
| MLP and GraphSAGE | IMPLEMENTED BUT NOT FULLY VERIFIED | mlp.py, gnn.py, checkpoints, historical smoke tests and reports. Current runtime blocked by SAC; no new improvements measured. |
| Chronological graph | COMPLETE AND VERIFIED | gnn.build_causal_csr, disk_adapter graph and semantic verifier; prior synthetic leakage/recovery tests. card1 is an unverified proxy. |
| Experiment foundation / Phase 1a | COMPLETE AND VERIFIED | registry, provenance, splits, legacy import, baseline tag and manifests; prior tests and protected artifacts. |
| Fair comparison / Phase 1b | IMPLEMENTED BUT NOT FULLY VERIFIED | fair_runner.py and two-seed synthetic records. Exact IDs, train-only preprocessing, fixed 0.5 threshold and no-neighbour ablation implemented. Real comparison absent. |
| Real-data preparation, compact cache and recovery | IMPLEMENTED BUT NOT FULLY VERIFIED | disk_adapter.py, cache_reuse.py, 108-test historical receipt. Real preparation blocked before execution on 2026-11-13; no READY real cache. |
| Phase 1 model improvement | BLOCKED | No fair real-data measurements; SAC blocks torch_python.dll. No architecture, loss or hyperparameter improvement can be claimed. Frozen baseline protocol must remain unchanged. |
| Temporal / entity evaluation | PARTIALLY IMPLEMENTED | Historical posthoc.py and synthetic fair_runner slices; both import torch. Need independent ID-aligned diagnostic reporting with single-class handling. |
| Phase 2 drift / anomaly intelligence | NOT IMPLEMENTED | No dedicated drift monitor or independent anomaly baseline; card1 novelty slices alone do not detect emerging fraud. |
| Phase 3 universal ingestion | NOT IMPLEMENTED | Existing scoring upload parses model-specific CSVs; no canonical configurable schema or mapping workflow. |
| Saved model scoring | COMPLETE AND VERIFIED | scoring.py, API SGD path and blocked-torch tests. Neural runtime is blocked. Generic data cannot automatically feed IEEE-trained models. |
| React / FastAPI / Streamlit | PARTIALLY IMPLEMENTED | Existing integrated React scoring/reports/graph metadata UI and Streamlit fallback. No persistent transaction/entity/case investigation. Keep React as primary, no competing app. |
| Explanations / case management / feedback | NOT IMPLEMENTED | No case store, review audit trail or feedback workflow. |
| Phase 5 engineering | PARTIALLY IMPLEMENTED | Bounded CSV uploads, validation, CORS allowlist, lazy neural imports, API tests. Authentication, roles, rate limits, case audit and operational documentation missing. |
| Deployment | PARTIALLY IMPLEMENTED | Local startup documented; no verified container deployment. Local stability takes priority. |

## Evidence and constraints

- Inspected source, tests, frontend, Streamlit, artifacts, reports and experiment records.
- Starting commit: `0bfbfdc2ff833759bf1bc9eea184defefd047823`, branch
  `phase1-experiment-foundation`; `main` and `v0.1-baseline` preserved.
- Existing untracked `.vscode/` and `demo_transactions.csv` belong to the user.
  They are preserved, not staged. A new ignored reports/generated/development_*/before.json
  captures source, raw data, artifacts, registry records and these files before edits.
- Most recent full-suite receipt is historical: 108 passed on 2026-11-11. It is
  not a current test result. Tests importing torch must not be run against the blocked DLL.
- Frozen manifest, IDs, original checkpoints and evaluation reports are immutable.
- Windows environment, dependencies, SAC, Defender, WSL and Ubuntu are not changed.
- Existing frozen runner uses outer labels for reporting only, no selection.
  Future hyperparameter/loss/architecture studies need a separately versioned,
  reviewed protocol; this development does not silently change that policy.

## Stage 1 implemented and verified (2026-11-24)

- Extracted reporting-only metrics into evaluation.py; existing valid-input metric
  values and fair-runner re-export are preserved. No threshold, training or graph
  policy changed. Added exact prediction ID-set and per-ID timestamp verification,
  strict reference-before-evaluation checks, tied-time slices, seen/unseen/missing
  proxy slices and safe empty/single-class metrics. No fitting or label selection.
- Moved the existing numeric preprocessing functions without algorithm changes into
  experiments/numeric_preprocessing.py so disk-adapter tests do not import torch.
- Added --without-torch test mode: ignores neural-only modules and explicitly
  deselects five tests requiring the runtime; never probes the blocked DLL.
- Focused evaluation tests: **14 passed, 0 failed**.
- Current independent regression suite: **96 passed, 0 failed, 0 errors, 0 skipped;
  5 deselected**, 151.407 seconds. Two neural-only modules were not collected.
  Command: `python -B -m pytest --without-torch -p no:cacheprovider
  --junitxml=reports/generated/development_20261123T212703Z/stage1.xml -q`.
- Two existing warnings: Starlette/httpx deprecation; SGD convergence in a tiny
  synthetic API fixture. No original model was trained or overwritten.
- The frozen-manifest pin, cache corruption/recovery and blocked-neural API paths
  passed. Real neural training/inference remains unverified and blocked.

## Current implementation task

Stage 2 synthetic verification of distribution monitoring, entity novelty and an
independent reference-only Isolation Forest baseline; then canonical ingestion
verification and integration into the existing FastAPI/React application.

## Completion criteria still open

Fair real-data preparation/comparison; measured model improvements; validated
neural anomaly/graph-anomaly studies; broader dataset adapters; production-scale
security and deployment validation. Software capability is not research evidence.

## Current development verification

Stage 1 receipt above is current. Stages 2–5 source drafts are in progress and are
not yet claimed verified. Further receipts will be appended after execution.
