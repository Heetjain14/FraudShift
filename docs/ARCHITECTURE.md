# FraudShift Architecture

This document is the source-aligned architecture reference for the local FraudShift research platform. It describes implemented paths and labels unverified or future capabilities explicitly.

## System overview

FraudShift has four cooperating layers:

1. A React/Vite frontend presents scoring, ingestion, investigation, intelligence, cases, reports and methodology.
2. A FastAPI service authenticates requests and exposes model, report, ingestion, monitoring and investigation routes.
3. Python model and intelligence modules prepare features, score compatible data, construct temporal candidate relationships, and compute drift/novelty/anomaly diagnostics.
4. An SQLite investigation store persists imported canonical transactions, cases, assignments and append-only audit events.

```mermaid
flowchart LR
  User[Analyst browser] --> React[React/Vite frontend]
  React -->|Bearer HTTP + CORS| API[FastAPI application]
  API --> Access[access.py: token and role checks]
  API --> Ingest[ingestion.py: inspect, map, normalize]
  API --> Service[api.py: model metadata and scoring]
  API --> Platform[platform_api.py: investigation routes]
  Service --> Models[baseline.py / mlp.py / gnn.py]
  Platform --> Intelligence[intelligence.py: drift, novelty, anomaly]
  Platform --> Store[investigation.py]
  Store --> SQLite[(data/processed/investigation.sqlite3)]
  Store --> Audit[hash-linked append-only events]
```

## Frontend architecture

The shell and navigation live in `frontend/src/App.tsx`. It owns the local health/model/report bootstrap, centralized Session Access control, bearer-token refresh revision and module selection. `frontend/src/lib/api.ts` stores the token in browser `sessionStorage` and adds `Authorization: Bearer ...` to requests.

`frontend/src/InvestigationContext.tsx` preserves selected dataset, transaction, detail, related activity, entity evidence, intelligence report and case ID while an analyst moves between workspace tabs and Case Management.

`frontend/src/ModulePages.tsx` provides distinct module shells. Investigation Workspace is a three-tab workflow (data integration, transaction investigation and emerging intelligence); Case Management remains separate. `frontend/src/InvestigationWorkspace.tsx` contains the API-backed data, transaction, intelligence and case sections and can render each section independently. `frontend/src/index.css` provides the dark fintech visual system, responsive layouts and lightweight CSS depth effects. No WebGL or heavy 3D dependency is required.

## Backend architecture

- `src/fraudshift/api.py` creates the FastAPI application, health/readiness routes, model metadata, reports and scoring endpoint.
- `src/fraudshift/access.py` validates bearer credentials, actor identity and viewer/analyst/admin roles.
- `src/fraudshift/platform_api.py` mounts `/api/investigation/*`: schema, inspection, dataset ingestion/listing, transactions, entities, comparisons, cases, exports, audit verification and monitoring.
- `src/fraudshift/ingestion.py` defines the canonical fields, aliases, adapter declarations, CSV limits, timestamp semantics and quality validation.
- `src/fraudshift/intelligence.py` implements PSI, KS, sequential drift, novelty, relationship diagnostics and independent anomaly baselines.
- `src/fraudshift/investigation.py` owns SQLite schema, transactions, case operations and hash-linked audit verification.

## Data ingestion flow

```mermaid
flowchart TD
  Upload[CSV upload] --> Inspect[/api/investigation/inspect]
  Inspect --> Map[Automatic suggestions + analyst mapping]
  Map --> Validate[Schema, size, duplicate, missing and timestamp validation]
  Validate --> Canonical[Canonical transaction frame]
  Canonical -->|optional compatible SGD| Score[/api/score or ingestion scoring]
  Canonical --> Register[SQLite dataset registration]
  Register --> Investigate[Transactions, entities and cases]
```

Canonical fields are `transaction_id`, `timestamp`, `amount`, `currency`, `sender_id`, `receiver_id`, `merchant_id`, `payment_method`, `device_id`, `location`, `transaction_status` and optional `fraud_label`. Unknown source columns are reported and excluded. Missing relationships, labels or identities are never invented.

IEEE-CIS `TransactionDT` is an elapsed numeric field. Relative imports preserve numeric values and require a declared unit; they do not fabricate dates. Calendar numeric timestamps require an explicit unit and origin. Ingestion acceptance does not imply compatibility with the IEEE-trained model feature contract.

## Model architecture

The saved classical path uses the feature preparation and scoring logic in `baseline.py` and the service wrapper in `api.py`. The project also preserves MLP and GraphSAGE implementations in `mlp.py` and `gnn.py`.

The historical GraphSAGE experiment has 590,540 labelled transaction nodes, 378 numeric features and 4,398,606 temporal candidate edges. `card1` connects a later event to up to eight strictly earlier candidate events with the same non-missing proxy value. Equal timestamps do not connect; labels are excluded from graph context. The model uses two mean-aggregation layers. `card1` is not a verified customer identity.

Historical SGD, MLP and GraphSAGE runs used different eligible training volumes. Their reports remain preserved historical evidence; they do not establish model superiority or a fair four-model real-data comparison. Current Windows evidence treats the saved SGD runtime as loaded while neural execution remains unverified where Application Control blocks PyTorch.

## Temporal intelligence flow

`POST /api/investigation/compare` loads two registered datasets and applies the existing `emerging_report` chronology guard. The maximum reference timestamp must be strictly less than the minimum current timestamp. Tied timestamps cannot cross. Timestamp interpretation, relative units and adapter semantics must agree. The frontend displays row counts, available timestamp ranges and selected transaction context.

The output keeps these concepts separate:

- Fraud probability: supervised model output, when a compatible score exists.
- Anomaly score: independent deviation or Isolation Forest output, not a fraud probability.
- Novelty: unseen entities or relationships relative to the reference window.
- Drift: distribution or sequential warning; it is not confirmed concept drift.

## Investigation and case flow

The analyst inspects and imports a dataset, selects transactions through `/datasets/{id}/transactions`, opens detail and explanation data, requests related transactions and entity history, then carries the selected context through the Investigation Workspace tabs. The shared React context keeps the selection available in Case Management.

Case writes use `/cases` and `/cases/{id}/actions`. The backend validates status, priority, assignment and feedback permissions. Feedback is persisted as an analyst assertion with `ground_truth=false` and `use_for_training=false`. Case and dataset exports are authenticated. Audit events are append-only and hash-linked.

## Persistence and audit

`InvestigationStore` creates or migrates the local SQLite schema without destructive changes. Dataset registrations store provenance, normalized transactions and source hash. Cases, assignments, entities and events are separate tables. Dataset listing includes read-only usage counts for assigned transactions, referenced cases and audit events. Analyst-authorized archive/restore is append-only and hides a registration from active selectors without deleting rows, source files, cases or audit history. Comparison history is not persisted by the current backend, so the UI reports that limitation rather than inventing history.

Permanent dataset deletion is intentionally unavailable. Archive operations are server-enforced, analyst-authorized and audited; usage counts are displayed before confirmation, and archived registrations can be restored. Uploaded CSVs, cases, findings, audit records and experiment artifacts are never deleted by this workflow.

## Authentication and API communication

The local startup script supplies `FRAUDSHIFT_API_TOKENS` and an allowlisted `FRAUDSHIFT_CORS_ORIGINS`. FastAPI middleware handles authentication, request IDs, rate limits, security headers and bounded public errors. The browser token remains in `sessionStorage`; it is not committed, logged or embedded in the frontend bundle.

## Important design decisions

- Chronology is fail-closed; overlapping and tied windows are rejected.
- Data mapping is explicit and unknown columns are not silently treated as identities.
- Model compatibility is separate from universal ingestion.
- Historical artifacts and frozen protocols are preserved, not rewritten.
- Analyst feedback is evidence for review, not automatic training truth.
- Graph relationships are source/protocol-defined; the UI does not fabricate a general graph.
- Local generated data, databases, reports, checkpoints and raw datasets are ignored by Git.

## Current limitations and future architecture work

- No valid fair real-data Phase 1B comparison has completed.
- Neural inference and production deployment are not verified.
- Browser and responsive UI QA remain manual where browser tooling is unavailable.
- Dataset comparison history is not persisted.
- Permanent dataset deletion is not supported; archive/restore is the safe registration lifecycle operation.
- A production architecture would require managed identity, secret management, durable database controls, retention policy, tenant isolation, observability and deployment validation.
