# Local investigation workspace

This extends the existing React + FastAPI application. Streamlit remains a legacy
review fallback. No new frontend or training service was introduced. This is a
single-machine research prototype, not a certified production payment system.

## Start locally

Use the existing Windows environment. Do not reinstall packages or change Windows
security settings. Start from the repository root. No `.env` loader is installed;
set configuration in the API process environment explicitly.

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
# Supply a long random secret from your approved secret manager; never commit it.
# Example configuration structure, with YOUR actual token substituted locally:
$env:FRAUDSHIFT_API_TOKENS = '{"YOUR-LONG-RANDOM-SECRET-HERE":{"actor":"analyst-name","role":"analyst"}}'
.\.venv\Scripts\python.exe -B -m uvicorn fraudshift.api:app --app-dir src --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
Set-Location frontend
npm.cmd run dev
```

Open the local Vite address, select **Investigation workspace**, enter the configured
token and choose **Connect / refresh**. The browser retains credentials only in
memory; refreshing the browser clears them. No real token is supplied or generated
by this repository. `npm.cmd` is the normal Windows npm entrypoint and needs no
PowerShell execution-policy changes. Existing node_modules must already be present.

Without configured credentials, anonymous local access is limited to reads and
existing offline scoring; persistent dataset/case writes require an authenticated
analyst. When tokens are configured, API requests except health require a valid
token. Viewer tokens can inspect data; analyst/admin tokens can mutate the local
workspace. All authorized viewers share workspace visibility; there is no tenant
or per-case access isolation. Keep the service on loopback. Never put tokens into
Vite environment variables or browser persistent storage.

## Workflow

1. Inspect a UTF-8 CSV (10 MiB, 10,000 rows and 512 columns maximum). Automatic
   detection proposes unambiguous aliases only. Review or change each mapping.
2. Map transaction_id, timestamp and amount. Canonical library callers may configure
   required fields, but the investigation API requires these three. Optional sender,
   receiver, currency, merchant, device, location, status, method and observed label
   fields are supported. IDs retain leading zeros. Duplicate/missing IDs fail.
3. Declare the timezone of naive dates (default explicitly UTC). Numeric timestamps
   require a unit and origin. For IEEE-CIS, TransactionDT is elapsed time, not Unix
   time: supply its declared origin; do not invent a calendar date. Alternatively
   use the ingestion library with timestamp optional for non-temporal inspection.
   card1 is never mapped automatically to sender or receiver identity.
4. Unmapped columns are discarded from persistent storage. Amounts are finite
   numeric values; negative amounts are permitted for refunds. Currencies are not
   converted. Labels accept only 0/1/missing and remain unverified observations.
5. Optional saved SGD scoring uses original model-compatible CSV columns and the
   saved threshold; canonical mapping does not make an arbitrary dataset compatible
   with an IEEE-trained checkpoint. Numeric predictor parsing is separate from
   string ID parsing. ID-aligned scores, model hash, timestamp and exact linear
   transformed-feature contributions are retained. Contributions describe model
   logits; they are not causal explanations or evidence of fraud.
6. Search IDs, filter scored rows by risk, inspect transaction context and sender
   history. Transaction context includes strictly earlier same-sender observations
   only. Entity browsing is retrospective and can show the full imported history.
7. Compare an earlier reference dataset with a strictly later current dataset.
   No timestamp tie may cross the boundary. Use one currency per analysis. The API
   accepts entity-field choice; the current UI defaults to sender_id. Optional
   reference-only anomaly scoring needs at least 30 reference rows.
8. Create cases, assign transactions, add notes, change status and record review
   assertions. Feedback requires an existing assignment. `confirmed_fraud` is the
   analyst's recorded decision; persisted events explicitly set `ground_truth=false`
   and `use_for_training=false`. No automated retraining exists.
9. Export canonical transactions and available model results to CSV. Leading
   spreadsheet formula markers are neutralized. Dataset/case identifiers are generated
   by the server, not used to construct filesystem paths from user input.

## Methods and interpretation

- PSI uses reference quantile bins, unbounded outer bins, a missing bucket and 0.5
  pseudocount smoothing. A fixed 0.2 exploratory flag requires 30 finite samples in
  both windows. This is not a calibrated sequential alarm.
- Two-sample KS statistics and asymptotic p-values are descriptive. Transactions
  may be dependent, repeated windows inflate false alarms, and there is no
  multiple-feature hypothesis-testing claim. ADWIN/Page-Hinkley were not added
  because a bounded retrospective comparison is the implemented workflow.
- Novel entities/pairs and hourly activity are observed behaviours, not fraud.
  Windows include inactive interior hours; frequency depends on window coverage.
  Hourly windows are capped at 10,000 hours to prevent unbounded resampling.
- Median/MAD anomaly scores use reference-fitted numeric statistics, an IQR fallback
  and a unit scale for fully constant predictors. Missing values use reference medians.
  Scores are absolute standardized deviations, not calibrated fraud probabilities.
  Isolation Forest was investigated but Windows Application Control also blocks
  sklearn.tree._criterion. Autoencoder/graph anomaly studies remain unimplemented.
- Optional observed-label prevalence reports label coverage explicitly. Upload
  selection and delayed labels can bias comparisons. Neither PSI nor KS establishes
  concept drift; no emerging-fraud research benefit has been measured here.
- evaluation.temporal_diagnostics requires exact prediction IDs and timestamps,
  strictly earlier reference rows, fixed caller-declared thresholds and unchanged
  input data. It never selects models or thresholds. Single-class AP/AUC are null.

## Persistence, security and operations

The store is `data/processed/investigation.sqlite3`, already Git-ignored. Raw uploads
are not saved. Canonical mapped fields, source hash, mapping, time interpretation,
available model provenance, cases and analyst events are retained. Mapped IDs and
notes may still be sensitive: use approved local storage and minimize note content.
There is no automatic retention/deletion policy or database encryption. Do not
publish the database or put it in Git.

SQLite foreign keys, immediate write transactions and parameterized queries protect
referential consistency and serialize audit-chain publication. Append-only event
triggers and SHA-256 chain verification detect ordinary edits. A privileged party
could rewrite the entire database/chain; no external notarization is claimed. Back
up consistently using SQLite's backup mechanism while stopped or under an approved
backup procedure, not by copying an actively changing database file blindly.

Requests receive no-store/nosniff headers and request IDs. Operational logging uses
route templates, status and timing, excluding bodies, query values, credentials and
transaction/entity identifiers. Persistent analyst actions carry authenticated actor
identities and UTC timestamps. The default limit is 120 requests/minute per
process/client identity. This is not a distributed rate limiter or DOS guarantee.
Bounded CSV parsing occurs after framework multipart parsing: an Internet deployment
also needs an authenticated reverse proxy with a request-body limit before parsing,
TLS, managed secrets, protected storage, tenant policy and independent security review.

API documentation: `/docs`; health: `/api/health`; operational counters:
`/api/investigation/monitoring`; local audit verification: `/api/investigation/audit`.
Authentication protects API data when configured; health intentionally remains
public. CORS is an origin allowlist, not authentication. Neither API health nor
saved neural checkpoint metadata proves that PyTorch execution works.

## Verification and deployment boundaries

Run `python -B -m pytest --without-torch -p no:cacheprovider` and
`npm.cmd run build` using the existing environments. The test option prevents actual
torch imports, excludes neural-only modules and deselects five runtime cases. Synthetic
SGD test fitting writes only temporary fixtures. No real-data training is authorized.

No Docker image or cloud deployment is claimed verified: a clean image would require
installing/resolving dependencies and separate deployment approval. Docker's existing
WSL distribution is not used. The recommended deployment remains a loopback-bound
API plus the existing Vite frontend. More specialized Elliptic/IBM AML adapters,
validated fraud clusters, neural explanations, cross-platform model replay and
broader research studies remain explicit follow-up work.
