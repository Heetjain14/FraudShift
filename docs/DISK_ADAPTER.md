# Disk-backed adapter and synthetic worker validation

The frozen IEEE-CIS manifest and experiment policies are unchanged. The adapter
implements preparation against that manifest, but **real-data training is disabled**
in this revision. There is no command-line real-data preparation/training switch.
No IEEE-CIS feature cache or new IEEE-CIS model was produced during validation.

## Commands

From the project root in PowerShell:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
# Read-only RAM/disk/PyTorch checks; exit code 2 means launch is blocked.
.\.venv\Scripts\python.exe -B -m fraudshift.experiments.disk_adapter preflight
# Generates an artificial CSV/manifest, prepares a cache, and runs 8 synthetic workers.
.\.venv\Scripts\python.exe -B -m fraudshift.experiments.adapter_validation --rows 320
```

Inspect a bundle without accepting partial output:

```powershell
.\.venv\Scripts\python.exe -B -m fraudshift.experiments.disk_adapter inspect --bundle '<new comparison directory>'
```

`prepare_dataset(plan_path, project_root, comparison_id)` is the future preparation
API. A real plan must use the exact committed manifest path and pinned SHA-256,
matching local ID-file hashes, membership hash, feature-list hash and source CSV
fingerprint. Do not call it on IEEE-CIS before launch-readiness approval. Resource
overrides and fault injection are rejected for real preparation.

## Preparation and label isolation

1. Validate all frozen ID arrays, membership, hash sampling and chronological split.
   Reject schema/ID/hash changes; do not regenerate or silently drop rows.
2. Reserve a new `experiments/comparisons/<unique-id>/` directory. A collision fails.
   Preserve an exact approved manifest/column-list copy and actual source snapshot.
3. Read at most 10,000 CSV rows at a time with explicit `usecols` and dtypes. Map
   every chunk through the complete ID-to-row index and verify its timestamps.
   Duplicate, missing, extra or changed IDs/times fail, even in discarded training rows.
4. Write selected numeric inputs into `raw.npy`, float32. Graph key hashing always
   uses float64 input keys, independently of chunk composition and missingness.
5. In a separate ID-validated pass, parse only selected training labels as numeric
   binary values. Outer label strings are not parsed, used or cached. Persist only
   `training_labels.npy`, aligned to `train_nodes.npy`.
6. Fit medians/means/scales a column at a time on training IDs. Transform bounded
   column blocks into `features.npy`. No whole-table float64 temporary is created.
   All-missing/constant handling preserves the accepted numeric policy.
7. Build disk-backed CSR arrays from metadata only. Nodes are selected training plus
   evaluation rows. Equal timestamps are processed as a group before updating key
   histories. No self/tied/future edges; missing keys have none. Verification checks
   every stored edge, so second-hop traversals have the same causal guarantee.
8. Seal file inventory, hashes, types, shapes, split IDs, feature names, graph and
   policy. `READY` means dataset cache ready, not that a model experiment is complete.

The feature array is shared read-only by all models; node rows are explicitly mapped
to TransactionID. Verification checks persisted ID sets against all frozen split
hashes. No baseline graph, normalized feature map or fitted parameters are reused.

## Isolated workers

`run_synthetic_workers` and the worker CLI refuse non-synthetic bundles or more than
5,000 selected nodes, before model creation. Removing a guard is not an authorized
launch mechanism. Future real-data activation needs a separate approved review of
the real launch path and strict resource policy; this revision cannot launch it.

Each model runs in a fresh subprocess, one at a time. SGD performs exactly 50
explicitly shuffled `partial_fit` passes with training-only fixed class weights.
Neural models perform exactly 2 epochs, with the frozen architecture/optimizer/
batch/seed settings. All four models use the same ID arrays and train-only transform.
The GraphSAGE control gets empty CSR arrays during both training and inference.

Prediction is batched; every checkpoint is reloaded and scores compared before
writing. Prediction CSVs are reloaded by ID, checking timestamp, split, probability
and alert alignment. Threshold is always the predeclared 0.5. No outer evaluation
labels are loaded by worker training or prediction, and no model selection occurs.

Only after every requested worker completes and passes verification are software
validation records published to the registry. These new records intentionally
contain no research performance metrics. Their data-cache seal references the
actual source/commit, feature protocol and preprocessing artifacts. Previous legacy
and synthetic records are neither edited nor replaced.

## Resource gates and failures

- Real preparation: at least 4 GiB available RAM, 5 GiB free disk and a successful
  fresh-process PyTorch import. Runtime preparation checks: at least 2 GiB available
  RAM, 512 MiB free disk and current process RSS no more than 2 GiB.
- Controlled synthetic checks use separate explicitly labelled small-fixture gates
  (256 MiB initial/128 MiB runtime available RAM, 10 MiB disk), with the same 2 GiB
  RSS cap. These do not weaken the real-plan gates. Test probes cannot override real
  preparation checks.
- Resource checks run between ingestion/transform blocks, graph blocks and worker
  batches. Checks are boundary-based, not a hard OS memory reservation or quota.
- PyTorch DLL/policy failures are reported, never repaired or bypassed automatically.
- Status updates use fsynced temporary files and atomic rename. Only transient
  Windows/OneDrive rename locks get a bounded retry (six attempts, <=0.75 seconds
  total retry delay); training and checkpoint creation are not silently retried.
- Keyboard interruption, resource failure or worker error leaves `INTERRUPTED`/
  `FAILED`. A hard kill can leave an in-progress state. Neither is consumable as
  ready/complete. Consumers require a completion seal and matching inventory.
- Recovery is a full restart under a new ID, not resuming partially imputed caches,
  optimizers or predictions. Preserve the failed directory and logs. No cleanup,
  baseline restoration or destructive Git operation is required.

## Local outputs

- Dataset states/logs/seal: `experiments/comparisons/<unique-id>/`.
- Immutable arrays, preprocessing, source snapshot and frozen copies: its `bundle/`.
- Each new worker: `experiments/runs/<unique-id>-<seed>-<model>/`, including state,
  log, checkpoint, predictions, execution metadata and completion seal.
- Successful software records: `run.json` in each model directory. Cache/checkpoint/
  prediction payloads stay local and ignored; records remain visible to Git.

The bundle seal and model completion seals cover integrity, not authenticity against
a malicious actor rewriting both artifacts and seals. Single-worker sequential
publication is supported; distributed/concurrent registry publication and partial
optimizer resume are outside this adapter's scope.


## Review hardening (2026-11-11)

New cache format v2 seals an exact frozen membership copy and independently checks
node-by-node ID/time/split alignment in bounded chunks. Existing v1 cache artifacts
remain unchanged and readable. All preparation/verification/worker memory maps and
CSV readers close deterministically; dense maps close before graph construction.
Prediction verification is chunked. New model outputs remain VERIFYING until their
post-write checks pass, then become COMPLETE. These storage/lifecycle changes do
not change the frozen feature, split, graph or model-training policies.

Retained caches cost roughly 0.8 GiB each at the planned dimensions, plus model
outputs. Partial attempts and status temporary files are preserved for diagnosis;
no automatic deletion is performed. Full inventory verification repeats substantial
bounded disk I/O. See EXECUTION_READINESS.md for scale estimates and launch blockers.


## Compact v3 preparation and reuse (2026-11-11)

New caches default to one-map in-place normalization of a newly reserved attempt's
own scratch; statistics are fitted before mutation. The closed normalized map is
promoted to features.npy with no overwrite. Original CSVs and old caches are never
mutated. Set retain_raw=True only to retain raw scratch in a new diagnostic cache.
The source fingerprint, original scratch digest, normalized payload and all retained
files remain recorded/verified; no retained payload is exempted from full hashing.

`cache_reuse.reuse_prepared_dataset` creates a reference-only attempt after exact
plan/source/cache verification. `verify_reference` rehashes the full source cache
on every use; it does not trust mtimes or chain references. The reference is not a
training entrypoint and does not activate the guarded real runner. See
RESOURCE_OPTIMISATION.md for the preparation-only benchmark command and measurements.

In-place partial maps cannot be resumed; failure still requires a new ID. Source
caches are not automatically deleted or garbage-collected. Prior v1/v2/v3 caches,
registry artifacts, input fixtures and historical reports remain unchanged.
