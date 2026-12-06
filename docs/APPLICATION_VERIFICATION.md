# Running-application verification — 2026-12-06

Starting commit: `9b05585`, existing Windows React/Vite + FastAPI application.
This report separates executed software checks from research and browser claims.
“Implemented and tested” below means the stated bounded software behavior passed;
it does not establish real-world fraud performance or production readiness.

## Executed application checks

The existing Vite server started at `http://127.0.0.1:5173/`. The final check ran
the existing FastAPI app under Uvicorn at `http://127.0.0.1:8000/`, with the actual
saved SGD checkpoint and historical report reader. A new, isolated investigation
database under the check's unique output directory held synthetic imports and cases.
Existing datasets, experiment records and the user's investigation database were
not changed. Session-only analyst/viewer credentials were generated in process;
they were not printed or persisted. Only this check's API server was shut down.

`scripts/verify_live_application.py` executes real loopback HTTP requests rather
than FastAPI TestClient calls. It never fits a model; a Python import guard prevents
any actual PyTorch import. **53 checks passed, 0 failed** in the final run:

- FastAPI startup; SGD checkpoint load; honest neural runtime status; saved common
  and original evaluation reports served separately.
- Vite entry HTML and transformed React module delivered over HTTP. Delivered API
  module targets the running backend's default address. Allowed-origin CORS
  preflight and readable authentication errors passed.
- Actual SGD scoring on two synthetic model-schema rows, with IDs preserved and
  finite probabilities. Actual SGD scoring during canonical ingestion, followed by
  saved-model explanation whose logit reconstructs its own row's probability to 1e-6.
- CSV inspection, automatic mapping, manual mapping submission, persistent import,
  invalid amount rejection, search, transaction context restricted to earlier times,
  entity history, observed receivers and transaction CSV export.
- Two synthetic 40-row windows: PSI shift flag, 40 unseen-entity rows and 40 large
  reference-only MAD anomaly scores. Reversed chronology rejected. These intentionally
  shifted artificial windows are not evidence of emerging-fraud detection accuracy.
- Case creation, assignment, note, status and analyst feedback; independent database
  connection confirms persistence. Feedback retains `ground_truth=false` and
  `use_for_training=false`. Audit hash chain verifies; monitoring counters, request
  IDs and no-store headers work.
- Invalid credentials, viewer writes, bad model, missing model features and missing
  dataset requests return expected 401/403/422/404 errors.

Machine-readable final receipt:
`reports/generated/live_application_20261206T162303Z-4f1561/result.json`.
Earlier narrower runs are preserved separately, not overwritten.

Final independent regression suite: **143 passed, 0 failed, 0 errors, 0 skipped**,
49.680 seconds; 5 neural-runtime tests deselected and 2 neural-only modules excluded
by `--without-torch`. Receipt: `reports/generated/live_application_verified_20261206.xml`.
Two existing warnings remain (Starlette/httpx deprecation and convergence in a tiny
synthetic SGD fixture). An intermediate run had 142 passes / 1 failure because an
existing exact-dictionary assertion omitted the added runtime_state field; the test
now checks the new unavailable state too. Its failed receipt is preserved as
`live_application_final_20261206.xml`. Changed Python AST parsing and diff checks pass.

## Browser boundary

The Browser skill was read and initialized. Selecting a browser for the local URL
returned **“No browser is available”**; documented discovery returned an empty list.
No extension installation, standalone browser workaround or Windows security change
was attempted. **No rendered browser interaction, screenshots, layout, charts,
file-picker upload, button clicks or browser-executed frontend/backend fetch is
claimed verified.** HTTP delivery, default URL compatibility and CORS passed; these
do not substitute for React execution in a browser.

The frontend TypeScript/Vite production build passed (597 modules, final Vite build
2.20 seconds). The existing ~615 kB minified JS bundle warning remains. Build success
does not prove rendering or accessibility. Browser QA remains the next validation task.

## File-level feature classification

| Phase / feature | Classification | File-level evidence and actual verification |
|---|---|---|
| 1: reporting-only aligned temporal/entity diagnostics | Implemented and tested | `src/fraudshift/evaluation.py`, `tests/test_evaluation.py`: exact IDs/times, chronology, slices, single-class handling, fixed thresholds; independent tests passed. |
| 1: saved SGD inference and explanations | Implemented and tested | `api.py`, `scoring.py`; live actual-checkpoint scoring and explanation reconstruction; `tests/test_api.py`, `tests/test_explanations.py`. |
| 1: historical comparison report delivery | Implemented and tested | `reporting.py`, `api.py`; `/api/reports` live check, `tests/test_reporting.py`, `tests/test_metrics_regression.py`. Historical results preserved; original generation provenance remains limited. |
| 1: fair comparison of four primary/control models | Partially implemented | `experiments/fair_runner.py`, `disk_adapter.py`, `disk_worker.py`, frozen execution plan; earlier synthetic evidence exists, current torch-free alignment/recovery tests pass. Real-data comparison absent; worker guard remains disabled for real training. |
| 1: neural model execution / improvements | Partially implemented | `mlp.py`, `gnn.py`, saved checkpoints exist; current inference/training unverified under blocked runtime. No runtime probe, new comparison or model improvement claimed. |
| 2: PSI/KS shift and missingness indicators | Implemented and tested | `intelligence.py`, `tests/test_intelligence.py`, `platform_api.py` compare route; live synthetic shift detected. PSI flag is exploratory; KS p-value descriptive. |
| 2: entity/pair novelty and hourly activity | Implemented and tested | `intelligence.emerging_report`, intelligence tests and live entity/novelty checks; proxy relationships only. |
| 2: independent robust anomaly baseline | Implemented and tested | `ReferenceAnomalyDetector`, intelligence tests and live 40-score synthetic run; reference-only MAD/IQR, raw deviation scores, not probabilities. |
| 2: advanced tree/neural/graph anomaly methods | Missing | No verified alternative implementation; historical sklearn tree-extension block documented. No repair attempted. |
| 3: canonical CSV/schema/automatic/manual mapping | Implemented and tested | `ingestion.py`, `tests/test_ingestion.py`, platform upload tests and live inspected/mapped imports; validation covers timestamps, amounts, IDs, optional fields and duplicates. |
| 3: IEEE elapsed-time adapter | Implemented and tested | `ingestion.py`, ingestion synthetic tests; explicit unit/origin required, card1 identity not invented. No real-data preparation performed. |
| 3: universal dataset semantics | Partially implemented | Bank/crypto use explicit generic mappings; `ingestion.ADAPTERS`. Dedicated Elliptic/IBM AML adapters absent and unsupported semantics rejected. |
| 4: search, risk details, earlier entity context | Implemented and tested | `investigation.py`, `platform_api.py`, API/store tests; live search, context, entity history and actual scored detail passed. |
| 4: cases, analyst feedback and persistence | Implemented and tested | `InvestigationStore`, platform routes, `tests/test_investigation.py`, `tests/test_platform_api.py`; live persistent case workflow and non-ground-truth feedback checks passed. |
| 4: transaction export | Implemented and tested | `platform_api.py` export; live CSV delivery and regression test of spreadsheet formula neutralization. |
| 4: React scoring/report/workspace components | Implemented but not tested | `frontend/src/App.tsx`, `InvestigationWorkspace.tsx`, `lib/api.ts`; compiled and served, but browser interaction/rendering not tested. This classification applies to UI behavior, not separately tested backend endpoints. |
| 4: case/evaluation exports, neural explanations, validated clusters | Missing | Transaction export and linear SGD explanations exist; these additional workflows do not. |
| 5: bearer roles and per-process rate limits | Implemented and tested | `access.py`, `api.py`, platform tests; live authentication/viewer-denial checks and regression tests for auth/rate-limit CORS. No multi-tenant isolation. |
| 5: audit history, hash chain and rollback | Implemented and tested | `investigation.py`, store tests; live audit verification and independent-connection persistence. Local tamper evidence only. |
| 5: request IDs, safe errors, monitoring | Implemented and tested | `access.py`, `platform_api.py`; live counters, errors and security headers; logging excludes bodies/tokens/entity query values. No external monitoring integration verified. |
| 5: local configuration/startup | Implemented and tested | `.env.example`, `docs/INVESTIGATION_WORKSPACE.md`, `frontend/package.json`; existing Python/Node environments successfully run the application. |
| 5: production deployment/security | Partially implemented | Loopback startup, CORS, roles and bounded uploads exist. No verified TLS/reverse proxy, container/cloud deployment, penetration testing, tenant isolation or managed retention/encryption. No production deployment claim. |

Paths in the table are under `src/fraudshift/` unless otherwise qualified.

## Bugs fixed during verification

1. Early authentication and rate-limit responses bypassed CORS. A new focused test
   reproduced **2 failures / 2 passes** before the fix. CORS now wraps the access
   guard; allowed origins can read errors, untrusted origins still receive no CORS
   access. Credentials, roles, allowlist and rate gates are unchanged.
2. Neural metadata was labelled “Ready” and counted as a loaded model on the
   overview. API `runtime_state` now distinguishes loaded/unverified/unavailable;
   the existing React overview counts only loaded models and labels unverified
   runtimes explicitly. Metadata availability remains backward-compatible. No
   neural import is needed for health/metadata and no model execution was invented.

## Reproduce and preserve

Start the existing frontend with `npm.cmd run dev` in `frontend/`, then from root:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B scripts/verify_live_application.py
.\.venv\Scripts\python.exe -B -m pytest --without-torch -p no:cacheprovider
```

The live check requires loopback port 8000 to be unused and frontend port 5173 to
be serving the existing default configuration. It refuses occupied API ports;
it never kills a pre-existing server. Every attempt gets a new report directory
and SQLite database. These synthetic fixtures remain available for inspection.

Before/after SHA-256 verification passed for **133 protected files** in the final
live check. Separately all **16 baseline artifact hashes** and complete frozen-plan
load/ID/membership/feature checks passed. Frozen manifest SHA remains
`4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f`.
Baseline tag object/target remain `7b434b7` / `c0b6f4e`. Untracked `.vscode/` and
`demo_transactions.csv` were preserved and excluded from staging.

No dependencies, lockfiles, security policies, PyTorch environment, raw datasets,
models, frozen research policies or historical experiment artifacts were changed.
No IEEE-CIS preparation, real-data experiments or model training ran in the live
check. The separate regression suite retains existing tiny synthetic training
fixtures in temporary directories; they are software tests, not research runs.
