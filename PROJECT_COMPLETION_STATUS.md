# FraudShift completion status

Updated 2026-12-06 (Asia/Calcutta). This is the current status; PROJECT_STATUS.md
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

Next independent task: browser interaction/layout QA of the new workspace when a
browser connection is available; then case/evaluation report exports and dedicated
dataset semantics. Real-data research is a separate blocked workstream.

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

Stage receipts above and the final receipt below are current.

## Stages 4 and 5 implemented (2026-11-24)

- Existing FastAPI app extended with investigation endpoints; existing React app
  extended with one workspace navigation item. No competing application created.
- SQLite canonical dataset storage, generated dataset/case IDs, transaction search,
  saved-score risk filtering, transaction detail and strictly earlier sender context,
  entity histories and observed connected receivers, and safe transaction CSV export.
- Optional saved SGD scoring retains exact ID alignment, saved threshold, source/model
  hashes and scoring timestamp. Bounded linear feature contributions reconstruct logits
  to float32 numerical precision. No fitting during explanation; no causal claim.
  Generic canonical data is not assumed compatible with the IEEE-trained checkpoint.
- Durable cases, assignment, state changes, notes and review decisions. Feedback
  records authenticated actor, timestamp and explicit ground_truth=false /
  use_for_training=false. No automated training consumption.
- Transactional append-only audit events with chained SHA-256 hashes and verification;
  tampering/rollback tests. This is local tamper evidence, not external notarization.
- Environment-configured bearer credentials and viewer/analyst/admin roles;
  authenticated analysts required for persistent dataset/case changes. Anonymous
  access is loopback-only and cannot persist analyst changes. No real secret was
  configured and no existing Python environment/security settings were changed.
- Bounded per-process rate limits, request IDs, no-store/nosniff response headers,
  safe validation/error responses, operational counters and route-template logging
  excluding tokens, bodies and transaction/entity values. CORS allows bearer headers.
- Local setup, limits, persistence, privacy, methods, deployment boundaries and
  unsupported features documented in docs/INVESTIGATION_WORKSPACE.md.

## Final current verification

- `python -B -m pytest --without-torch -p no:cacheprovider
  --junitxml=reports/generated/development_20261123T212703Z/final.xml -q`:
  **127 passed, 0 failed, 0 errors, 0 skipped; 5 deselected**, 104.350 seconds.
  Two neural-only test modules intentionally not collected. Import guard prevents
  an accidental actual torch import in this mode. This is not a neural regression.
- Current test counts: evaluation 14; ingestion 14; intelligence 5; investigation
  store 3; platform API/access 8; explanations 1. Remaining 82 passing cases are
  existing independent regressions, including 31 disk adapter and 9 cache/resource tests.
- Earlier application/API/store run: **14 passed**, 28.602 seconds. Intermediate
  integration run: **36 passed, 1 failed** due to an over-strict float64 tolerance
  applied to float32 linear contributions. Corrected to float32 tolerance; final
  suite passes. The failed XML is preserved as integration_failure.xml.
- `npm.cmd run build`: **passed** (TypeScript and Vite, 597 modules; final Vite build
  6.09 seconds). Existing-size bundle warning: ~615 kB minified JS exceeds 500 kB.
  No npm install, dependency or lockfile changes. Plain npm.ps1 was blocked by the
  existing PowerShell policy; normal npm.cmd worked without any policy change.
- Python AST parse of src/ and tests/, and `git diff --check`: passed.
- Preservation: **125 protected files verified byte-identical**, including raw data,
  saved artifacts, old registry entries, baseline manifest, configs, dependency files
  and user untracked files. Separate full frozen-plan verification passed for all
  ID arrays, membership, feature list and source CSV. No IEEE-CIS preparation ran.
- Existing two warnings retained: Starlette/httpx deprecation and convergence on a
  tiny synthetic SGD API fixture. No dependency repairs were attempted.
- Browser skill connection returned **no browser available**, confirmed by empty
  browser discovery. No browser end-to-end or visual-layout result is claimed.
  Backend integration and frontend compilation are verified independently.

## Current classification and remaining work

| Workstream | Current classification | What remains |
|---|---|---|
| Phase 1 independent diagnostics | COMPLETE AND VERIFIED | Frozen policies and valid-input metrics preserved; real model improvement is separate. |
| Phase 1 fair real comparison / improved neural models | BLOCKED | SAC, real preparation resources and separately reviewed research studies; no new model results. |
| Phase 2 retrospective intelligence | COMPLETE AND VERIFIED | Synthetic PSI/KS/novelty/activity/reference-anomaly functionality; no measured emerging-fraud advantage or concept-drift claim. |
| Phase 2 advanced anomaly/graph studies | BLOCKED / NOT IMPLEMENTED | Isolation Forest native extension blocked; autoencoder and graph anomaly research absent. |
| Phase 3 generic/IEEE canonical ingestion | COMPLETE AND VERIFIED | Timestamp origin must be supplied for IEEE elapsed times; no relationships invented. |
| Phase 3 specialized adapters | PARTIALLY IMPLEMENTED | Bank/crypto mapping infrastructure only; Elliptic and IBM AML rejected pending dedicated semantics/tests. |
| Phase 4 investigation platform | IMPLEMENTED BUT NOT FULLY VERIFIED | Backend workflows tested and React builds; browser QA absent. Case/evaluation exports, validated suspicious clusters, neural explanations and richer time charts remain. |
| Phase 5 local engineering | IMPLEMENTED BUT NOT FULLY VERIFIED | Auth/roles/rate limits/audit/API integration tested; no penetration test, tenant isolation, encryption/retention policy, reverse-proxy deployment or cloud/container validation. |

Do not mark the research project complete. Historical holdout exposure, anonymous
feature timing assumptions, proxy identities and unexecuted fair comparisons remain
limitations. Both the PyTorch and sklearn tree-extension Application Control blocks
are preserved; no bypass, repair, Ubuntu/WSL setup or environment modification occurred.

## Delivered file inventory

Created: evaluation.py, experiments/numeric_preprocessing.py, intelligence.py,
ingestion.py, investigation.py, access.py, platform_api.py (under src/fraudshift/);
frontend/src/InvestigationWorkspace.tsx; tests/test_evaluation.py,
test_intelligence.py, test_ingestion.py, test_investigation.py, test_platform_api.py,
test_explanations.py; this status file and docs/INVESTIGATION_WORKSPACE.md.

Modified: src/fraudshift/experiments/fair_runner.py (report/preprocessing extraction
only), src/fraudshift/api.py, src/fraudshift/scoring.py, tests/conftest.py,
tests/test_disk_adapter.py (import location only), frontend/src/App.tsx,
frontend/src/lib/api.ts, frontend/src/index.css, README.md and .env.example.

Historical PROJECT_STATUS.md remains unchanged. Test receipts and protection snapshots
are local Git-ignored reports/generated/development_20261123T212703Z/ artifacts.

## Continuation: evaluation alignment hardening (2026-12-06)

Inspection found stages 1–5 already committed as 58ba83c, ebbad5a and 2657b99.
Their implementation was retained, not rebuilt. This continuation completed an
additional stage-1 validation increment in evaluation.py and test_evaluation.py:

- Reject duplicate column names before indexing; reject colliding diagnostic roles.
- Reject boolean IDs (which otherwise compare equal to numeric 0/1), boolean times,
  missing/nonfinite prediction times and incompatible timestamp domains before joins.
- Require consistent numeric/datetime and naive/timezone-aware domains across all
  three tables. Equivalent timezone-aware instants remain accepted. No implicit
  conversion of elapsed times to dates or selection of timezone origins occurs.
- Existing exact ID-set, per-ID timestamp, chronological separation, tied-time slices,
  single-class handling and fixed-threshold reporting remain unchanged.

Executed verification using the existing Windows environment:

- Focused evaluation suite: **24 passed, 0 failed** (10 new regression cases).
- Full independent suite: **137 passed, 0 failed, 0 errors, 0 skipped**, 46.177 seconds;
  5 neural-runtime cases deselected and 2 neural-only modules excluded by the existing
  --without-torch mode. PyTorch imports are actively blocked in this mode.
- Receipt: reports/generated/evaluation_alignment_20261206.xml. Two existing warnings
  remain (Starlette/httpx deprecation and convergence in a tiny synthetic SGD fixture).
- **122 protected files** matched the prior protection snapshot, including raw data,
  artifacts, historical run records, frozen IDs, configurations and untracked user
  files. All **16 baseline manifest hashes** passed. Full load_plan verification of
  frozen membership/IDs/schema passed; frozen manifest SHA remains
  4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f.
- Preservation receipt: reports/generated/evaluation_alignment_preservation_20261206.json.
  Baseline tag object and target remain 7b434b7 and c0b6f4e. git diff --check passed.

No frontend changes were needed for this increment; no browser or frontend build
result is claimed for this run. No IEEE-CIS preparation, experiment execution or
training ran. No dependency, security, frozen-policy or historical artifact change.

Remaining work: browser interaction/layout QA, case/evaluation exports, dedicated
dataset adapters and production security/deployment validation. Existing stages 2–5
passed their independent tests in the current full suite; their broader research,
browser and deployment limitations above remain. Neural execution and real-data
research remain blocked/unverified; no model improvement or project completion claimed.

## Running application audit and fixes (2026-12-06)

Starting from 9b05585, inspected all five phases and exercised the existing React +
FastAPI application. Full file-level feature classifications and reproducible checks
are in [docs/APPLICATION_VERIFICATION.md](docs/APPLICATION_VERIFICATION.md). This
section is the latest verification evidence, superseding earlier test counts.

- **Live HTTP: 53 passed, 0 failed**. Uvicorn served the actual app on loopback 8000,
  using the real saved SGD checkpoint and historical reports. Synthetic imports
  and cases went to a unique check-only database; no existing workspace was changed.
- Verified actual SGD probabilities and exact-ID output, saved linear explanation
  reconstruction, CSV inspection/mapping/import/invalid-value handling, search,
  strictly earlier entity context, entity history, transaction export, synthetic
  PSI/novelty/MAD anomaly outputs, case assignments/notes/status/feedback, persistence,
  audit verification, auth/role errors, monitoring counters and security headers.
- **React starts**: Vite ready on 127.0.0.1:5173. Entry HTML/transformed module and
  frontend API module served over HTTP; backend default matches, CORS preflight passes.
  **Frontend build passed**: TypeScript/Vite, 597 modules, 2.20 seconds; existing
  ~615 kB bundle warning remains. No dependency change.
- **Browser testing blocked**: browser selection returned “No browser is available”;
  documented discovery returned []. No rendered UI, chart/dashboard layout, browser
  CSV selection/clicks or browser-executed frontend/backend communication was tested.
  HTTP delivery/CORS/build checks are separate evidence and do not verify those UI flows.
- Fixed a reproduced CORS middleware-order bug: 401/429 early responses now carry
  headers for allowed frontend origins so React can read their errors. Regression
  tests cover 401/403/429 and reject untrusted origins. Before fix: 2 failed / 2 passed.
- Fixed misleading model-readiness reporting: metadata-only neural checkpoints now
  have runtime_state=unverified, distinct from loaded/unavailable. The existing React
  overview counts loaded models and labels unverified runtimes. No PyTorch probe.
- **Final regression: 143 passed, 0 failed, 0 errors, 0 skipped**, 49.680 seconds;
  5 runtime tests deselected and 2 neural-only modules excluded with --without-torch.
  Six new regression cases cover CORS and runtime status. Two existing warnings remain.
  One intermediate failure was an old exact-dict assertion missing the new status
  field; it was updated and the complete suite rerun successfully.
- Final live receipt: reports/generated/live_application_20261206T162303Z-4f1561/result.json.
  Final JUnit: reports/generated/live_application_verified_20261206.xml. Intermediate
  successful/failed receipts are preserved. Live helper: scripts/verify_live_application.py.
- Preservation: **133 protected file hashes unchanged**, including datasets, models,
  historical experiment records, frozen policies/IDs and untracked user files.
  **16/16 baseline hashes**, full frozen-plan load verification and original baseline
  tag checks passed. Changed Python AST parse and git diff --check passed.

Phase classification: (1) partially implemented overall: independent diagnostics,
saved SGD and report delivery tested; real fair neural comparison absent/unverified.
(2) drift/novelty/reference anomaly implemented and tested on synthetic data; advanced
anomaly research missing. (3) canonical generic/IEEE mapping implemented and tested;
specialized universal dataset semantics partial. (4) backend investigation implemented
and tested; React interactions implemented but not tested; case/evaluation exports
and neural explanations missing. (5) local controls implemented and tested; production
deployment/security partial. Detailed per-feature evidence is in the linked report.

Remaining blockers: no connected browser; neural runtime remains blocked/unverified;
real-data fair-comparison work remains unexecuted. Next steps are connected-browser
interaction/layout QA, followed by the previously listed missing exports/adapters and
production safeguards. No real-world fraud performance, deployment readiness or
research completion is claimed. No real-data preparation/training/experiments,
environment changes, Windows security changes or historical artifact edits occurred.
