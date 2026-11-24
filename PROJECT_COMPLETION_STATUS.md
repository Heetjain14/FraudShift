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

Integrate and verify the existing React/FastAPI investigation workspace and local
access controls. Browser interaction verification depends on an available browser.

## Stages 2 and 3 implemented and verified (2026-11-24)

- intelligence.py: reference-quantile PSI with explicit missing bucket, descriptive
  KS statistic/p-value, minimum-sample guard, strictly separated chronological
  windows, entity novelty, directed-pair novelty, hourly activity and optional
  observed label prevalence. Currency pooling and tied-time boundary overlap fail.
- Independent reference-only anomaly baseline uses median/MAD deviations, IQR
  fallback and explicit constant-feature unit scaling. Output is not a fraud
  probability. Isolation Forest was investigated but Application Control blocks
  sklearn.tree._criterion; the initial focused run failed collection with that
  ImportError. No security/dependency change or further import retry was attempted.
  Isolation Forest and neural anomaly models remain blocked/unverified.
- ingestion.py: bounded UTF-8 CSV parsing, unique headers/IDs, canonical schema,
  conservative aliases/ambiguity, manual mapping, numeric/label/timestamp validation,
  explicit numeric time unit/origin, timezone normalization, optional missing values,
  unknown-field exclusion and IEEE-CIS field support without inventing card identities.
- Generic, bank-style and crypto aliases share explicit mapping infrastructure;
  Elliptic and IBM AML semantics remain unsupported and are rejected, not guessed.
- Focused synthetic verification: **19 passed, 0 failed, 0 errors, 0 skipped**,
  3.593 seconds (5 intelligence and 14 ingestion tests).
  Command: `python -B -m pytest tests/test_intelligence.py tests/test_ingestion.py
  --without-torch -p no:cacheprovider --junitxml=reports/generated/development_20261123T212703Z/stage2_3.xml -q`.
- No real-data evaluation, model fitting, threshold tuning or original artifact writes.

## Completion criteria still open

Fair real-data preparation/comparison; measured model improvements; validated
neural anomaly/graph-anomaly studies; broader dataset adapters; production-scale
security and deployment validation. Software capability is not research evidence.

## Current development verification

Stage receipts above are current. Stages 4–5 integration is in progress; isolated
API/store tests currently pass (14 tests including existing API regressions).
React production build passes, with a >500 kB chunk-size warning. Browser QA pending.
