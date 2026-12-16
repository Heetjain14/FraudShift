# FraudShift
### An End-to-End Intelligent Platform for Temporal Fraud Detection and Investigation

FraudShift is an end-to-end fraud detection and investigation platform designed to identify suspicious online-payment activity, analyse emerging fraud patterns, and support structured financial investigations as transaction behaviour evolves over time.

Traditional fraud detection systems often rely on historical transaction patterns and previously observed fraud indicators. However, payment ecosystems continuously change. Fraudsters adapt their behaviour, transaction patterns shift, and unfamiliar accounts, devices, merchants, and payment relationships emerge. These changes can make previously learned fraud patterns less effective.

FraudShift addresses this challenge by bringing together **machine learning, temporal graph learning, emerging-fraud intelligence, multi-source transaction ingestion, and an integrated investigation workflow** within one platform.

Rather than treating fraud detection as an isolated prediction task, FraudShift connects the entire process—from transaction data ingestion and risk analysis to suspicious activity investigation, case management, analyst feedback, and auditable records.

## What FraudShift Does

- **Intelligent Fraud Detection:** Uses machine learning models, including SGD, MLP, and GraphSAGE, to analyse transaction behaviour and generate fraud-risk scores.
- **Temporal Graph Learning:** Models relationships between transactions using historical interaction context to study how suspicious behaviour develops across connected entities over time.
- **Emerging Fraud Intelligence:** Analyses changes in transaction distributions, behavioural patterns, entity familiarity, and anomaly indicators to highlight potentially emerging risks.
- **Multi-Source Transaction Ingestion:** Converts supported banking, fintech, UPI-style, IEEE-CIS, and cryptocurrency transaction formats into a common canonical schema for downstream analysis.
- **Transaction and Entity Investigation:** Provides an investigation workspace to examine transaction details, related activity, entity relationships, risk indicators, and available model explanations.
- **Case Management:** Enables analysts to create and manage investigation cases, associate transactions, record investigation notes, update case status and priority, and review analyst decisions.
- **Audit and Reporting:** Maintains structured investigation records and tamper-evident audit history to support traceability and review of important actions.

## End-to-End Workflow

FraudShift connects the major stages of a fraud investigation process:

**Transaction Data → Data Integration → Fraud Risk Scoring → Temporal and Emerging-Risk Analysis → Transaction Investigation → Case Management → Analyst Feedback → Audit and Reporting**

This integrated approach brings predictive analysis and investigation operations together, allowing users to move from raw transaction data to structured investigation records within a single application.

## Application Screenshots

[View all FraudShift screenshots](Screenshots/)

## Intended Applications

FraudShift explores challenges relevant to:

- Digital banking and online-payment fraud analysis.
- Fintech and payment-platform transaction monitoring.
- UPI and other digital payment ecosystems.
- Cryptocurrency transaction-risk investigation.
- Identifying unusual transaction behaviour and unfamiliar entities.
- Supporting analyst-led fraud investigation and case review.
- Studying temporal changes in financial transaction networks.


## Why this problem matters

Fraud patterns evolve. A useful investigation system must preserve chronological ordering, avoid future-to-past leakage, expose data provenance, distinguish fraud risk from anomaly and drift signals, and let an analyst retain evidence and decisions over time.

Temporal graph learning is useful when trustworthy relationships exist: a later transaction can receive context from earlier related events without allowing future information to flow backward. In the current IEEE-CIS experiment, `card1` is only an anonymized candidate relationship proxy. It is not a verified customer, account, card, or cardholder identity.

## What FraudShift implements

| Capability | Evidence and boundary |
|---|---|
| Fraud-risk scoring | Saved SGD inference and scoring API are tested; neural runtime execution remains unverified where Windows controls block PyTorch. |
| Model research | SGD, MLP and GraphSAGE implementations and historical artifacts are preserved. The historical comparison used different training volumes, so model superiority is not established. |
| Temporal relationships | Graph construction enforces strictly earlier timestamps, excludes tied-time edges and does not use labels as graph inputs. |
| Universal ingestion | Canonical schema, generic/IEEE-CIS/UPI/banking/fintech/crypto declarations, explicit mapping, quality checks and calendar/relative timestamps are tested. Ingestion compatibility is not model compatibility. |
| Emerging intelligence | PSI, KS, Page-Hinkley, novelty, relationship-change and independent anomaly diagnostics are available. They are warnings and diagnostics, not confirmed fraud or proven concept drift. |
| Investigation | Transaction search, risk explanations, related transactions, entity history, shared workspace context and investigation summary are implemented. |
| Cases and audit | SQLite-backed cases, priorities/status, assignments, notes, feedback, exports and append-only audit verification are implemented and tested. Analyst feedback never becomes automatic training truth. |
| Local engineering | Bearer authentication, roles, CORS allowlisting, upload limits, rate limits, structured logging, readiness and SQLite integrity checks are tested. Production/cloud deployment is not verified. |

## Architecture

```mermaid
flowchart TD
  CSV[CSV or IEEE-CIS source] --> ING[Ingestion and explicit mapping]
  ING --> CAN[Canonical transaction representation]
  CAN --> PREP[Timestamp, quality and feature preparation]
  PREP --> MODEL[Compatible model selection]
  MODEL --> SCORE[Fraud score and explanation]
  CAN --> INTEL[Drift, novelty and anomaly diagnostics]
  SCORE --> UI[React investigation workspace]
  INTEL --> UI
  UI --> API[FastAPI API and authorization]
  API --> DB[(SQLite investigation store)]
  DB --> AUDIT[Append-only audit chain]
```

The detailed, source-aligned architecture is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Graph learning in plain language

The historical IEEE-CIS graph contains 590,540 labelled transaction nodes, 378 numeric features and 4,398,606 temporal candidate edges. Each later node can receive messages from up to eight strictly earlier transactions sharing the `card1` proxy. Equal timestamps do not connect, and labels are not graph features. The GraphSAGE model uses two mean-aggregation layers followed by a fraud-risk output.

An ordinary feature model scores a transaction from its own prepared columns. GraphSAGE additionally summarizes earlier candidate-neighbour context. That extra context is only meaningful if the relationship proxy represents a defensible relationship; `card1` is not verified identity data.

## Historical model comparison and limitations

The repository preserves historical SGD, MLP and GraphSAGE runs, chronological split artifacts and reports. Those runs used different eligible training volumes, so they are historical evidence rather than a fair superiority claim. No valid fair four-model real-data comparison has completed, no model is claimed to be best, and no real-world fraud-detection performance is claimed.

The current Windows evidence treats saved SGD inference as loaded. MLP and GraphSAGE metadata may be present while neural execution remains unverified. The immutable resource gate and Windows Application Control restrictions are not bypassed.

## Data and provenance

IEEE-CIS source files are not included. Obtain them through the dataset provider and follow the applicable terms: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection). Do not publish raw data or extracted samples without confirmed redistribution permission.

The local temporal demonstration generator creates two ignored files under `local/temporal_drift_demo/` from `data/raw/ieee_cis/train_transaction.csv`. It selects deterministic, strictly separated timestamp blocks and removes `isFraud` to match the existing demo convention. IEEE-CIS `TransactionDT` is elapsed time, not Unix time: import it as relative numeric time with an explicit unit and never fabricate a calendar origin.

## Installation

The supported Python range is declared in `pyproject.toml` as Python 3.10 through 3.12. Use the existing Windows virtual environment when available.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
Set-Location frontend
npm install
Set-Location ..
```

The saved SGD artifact expects scikit-learn 1.5.1. Keep Python dependency files and `frontend/package-lock.json` together when reproducing a local setup. No installation command downloads IEEE-CIS data.

## Start the backend

From the project root in PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-backend.ps1
```

The script uses `.venv\Scripts\python.exe`, binds Uvicorn to `127.0.0.1:8000`, creates or reuses a Git-ignored local analyst token at `local/fraudshift-analyst-token.txt`, and configures the local Vite origins. It prints the token only in the backend terminal for local entry.

Manual configuration is also supported:

```powershell
$env:PYTHONPATH = (Get-Location).Path + '\src'
$env:FRAUDSHIFT_API_TOKENS = '{"<long-random-token>":{"actor":"local-analyst","role":"analyst"}}'
$env:FRAUDSHIFT_CORS_ORIGINS = 'http://127.0.0.1:5173,http://localhost:5173'
.\.venv\Scripts\python.exe -m uvicorn fraudshift.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Check `/api/health`, `/api/readiness`, and `/docs` on `http://127.0.0.1:8000`. Stop the backend with `Ctrl+C`; restart it after changing token or CORS variables.

## Start the frontend

Open a second PowerShell terminal:

```powershell
Set-Location C:\path\to\FraudShift\frontend
npm.cmd install
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Or, from the project root:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\start-frontend.ps1
```

Open `http://127.0.0.1:5173/`. The frontend uses `VITE_API_BASE_URL` when set, otherwise `http://127.0.0.1:8000`.

## Authentication

Protected investigation and case endpoints require a bearer token. Generate a local token without putting it in source control:

```powershell
$bytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
$token = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+','-').Replace('/','_')
Write-Host $token
$env:FRAUDSHIFT_API_TOKENS = "{`"$token`":{`"actor`":`"local-analyst`",`"role`":`"analyst`"}}"
```

Enter the token in the centralized **Session Access** control. The frontend stores it only in browser `sessionStorage` and sends it as `Authorization: Bearer ...` for protected requests. Never publish a token, put one in `.env.example`, or include one in screenshots. Every local user should generate a separate token. This local mechanism is not production identity management; production deployments need a reviewed identity provider, secret management and authorization model.

## Typical analyst workflow

1. Start backend and frontend.
2. Connect through Session Access.
3. Open Investigation Workspace → Data Integration.
4. Inspect a CSV, map canonical fields and choose calendar or relative timestamp interpretation.
5. Import only after reviewing quality and model-compatibility warnings.
6. Select a dataset and investigate a transaction, related activity and source-provided entity values.
7. Compare a strictly earlier reference dataset with a later current dataset in Emerging Fraud Intelligence.
8. Review fraud risk, anomaly, novelty and drift as separate signals.
9. Create or update a case, assign transactions, add notes and record analyst feedback.
10. Review Reports & Audit and verify the local audit chain.

## Testing

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -B -m pytest --without-torch -p no:cacheprovider
```

```powershell
Set-Location frontend
npm.cmd run test:auth
npm.cmd run build
Set-Location ..
```

Generate the ignored temporal demonstration files with `\.\.venv\Scripts\python.exe scripts/create_temporal_demo_datasets.py`.

These checks verify software behavior and synthetic/local fixtures. They are not evidence of real-world fraud effectiveness. Browser QA remains a separate manual task where no browser automation backend is available.

## Repository structure

```text
src/fraudshift/       Python models, ingestion, intelligence, API and persistence
frontend/src/         React/Vite application and investigation workspace
tests/                Non-PyTorch backend and synthetic regression tests
frontend/tests/       Frontend contract checks
scripts/              Startup, preflight, verification and local dataset tools
docs/                 Architecture, research, phase and release documentation
configs/               Experiment configuration and frozen policy inputs
baselines/             Historical manifests and baseline evidence
experiments/           Public run metadata; generated payloads remain ignored
```

## Limitations and future work

- No fair real-data Phase 1B four-model comparison has completed.
- No model superiority has been established.
- Neural inference remains unverified under the blocked Windows runtime.
- Synthetic diagnostics are not real-world fraud evidence.
- `card1` is an unverified relationship proxy.
- Universal ingestion does not mean universal model compatibility.
- Production deployment, penetration testing, tenant isolation, encryption and retention controls are not verified.
- Browser interaction and responsive-layout QA remain manual where browser tooling is unavailable.
- Dataset registrations support analyst-authorized, audited soft archive/restore. Permanent deletion is unavailable; source files, transactions, cases and audit history are never removed by the workflow.

## Citation and License

The IEEE-CIS dataset is cited above and remains subject to its provider's terms.

**Copyright © 2026. All rights reserved.**

This project is publicly available for portfolio and educational review. No permission is granted to copy, modify, redistribute, or use the original source code without prior written permission.

Third-party datasets and dependencies remain subject to their respective licenses and terms.