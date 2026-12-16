# Preparation resources and verified cache reuse

2026-11-11 (Asia/Calcutta). No IEEE-CIS preparation, experiment or training was run.
The controlled measurements generate data; benchmark model-training count is zero.
The real-data worker remains disabled and the frozen policies remain unchanged.

## Why an attempt retained roughly 0.8 GiB

The frozen 258,786-node, 377-column float32 matrix contains 390,249,288 payload bytes
(372.17 MiB). Retaining raw and normalized matrices doubles that to 744.34 MiB,
before membership copies, graph/ID arrays, source snapshots and receipts. The raw
matrix is useful during preparation but is not a worker input. Preserving it for
every retry unnecessarily duplicates data already represented by the immutable
source CSV fingerprint and normalized cache.

New format-v3 caches default to compact preparation. Fit every training-only
statistic before any transformation, then transform bounded column blocks in the
attempt's own unsealed raw map. After complete transformation and map closure,
rename it to features.npy without overwriting any target. Record the original
scratch hash/size and storage mode. No original CSV or historical cache is edited.
`retain_raw=True` remains a diagnostic/benchmark comparison mode for new outputs.

This removes one dense file from both transient and retained cache storage. At the
frozen dimensions the expected saving is about 372 MiB per unique cache, reducing
roughly 0.8 GiB to roughly 0.4 GiB plus model predictions. These are dimensional
estimates, not measurements of real-data preparation.

## Reuse without relaxing verification

`cache_reuse.reuse_prepared_dataset` validates the exact requested plan, frozen IDs,
schema, source CSV fingerprint, complete cache SHA-256 inventory and semantic graph/
alignment checks. It reserves a new attempt record containing a reference to the
canonical READY cache; no feature or graph arrays are copied or recomputed.

`verify_reference` checks its completion receipt, source namespace, source seal and
plan identity, then freshly hashes every retained cache file and verifies semantics.
Reference chains and incomplete caches are rejected. There is no mtime/size-based
trust shortcut or cached positive verification result. Same-size/same-timestamp
corruption tests prove a new hash check occurs. Source files must remain available
and unchanged; deleting/moving the canonical cache invalidates its references.

Inside each full verification pass, inventory hashing already covered the column
list and frozen membership. Their verified digests are reused only within that
same pass instead of reading those bytes a second time. All retained payloads are
still hashed once on each independent verification/use. Smaller caches therefore
roughly halve repeated dense-payload integrity I/O; they do not eliminate it.

Reference directories are preparation records, not executable experiment runs.
No reference automatically launches workers or changes the disabled real-data
runner. A future approved orchestrator must resolve/verify the canonical source
while keeping model attempt IDs distinct. No new model registry records were
created by these benchmarks.

## Controlled measurement

Command, from the project root in PowerShell:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -m fraudshift.experiments.preparation_benchmark --rows 5000 --columns 377
```

Generated input: 5,000 rows, 377 numeric columns; selected cache: 694 training,
750 validation and 750 holdout rows (2,194 total). Three fresh child processes
measure retained layout, compact layout, and verified reuse. No fitting/scoring
function is invoked. Dataset generation is outside child preparation timings.

The fixture uses the existing explicitly bounded synthetic-validation gates, not
the real-data launch path. Strict real preflight is also reported and remains
blocked below 4 GiB available RAM. No 4 GiB/5 GiB gate was lowered or bypassed.

Final measured trial: `20261110T201257Z-prepbench-synthetic-24cf` (UTC identifier).

| Mode | Preparation wall s | Verification wall s | Peak RSS MiB | Observed peak / final logical MiB |
|---|---:|---:|---:|---:|
| Retained raw + normalized | 3.459387 | 0.190386 | 97.9 | 6.802 / 6.802 |
| Compact in-place | 3.527888 | 0.188299 | 97.8 | 3.647 / 3.647 |
| Verified reuse reference | 2.000913 | 0.068112 | 76.8 | 0.000485 / 0.000485 |

Compact peak/retained logical storage is about 46% smaller on this fixture; a new
reuse reference adds 508 bytes. All three modes and the earlier non-in-place trial
have identical normalized-feature SHA-256 values. RSS between retained and compact
is effectively unchanged at this small scale; no significant RAM reduction or
real-data speedup is claimed.

Fresh verification hash-byte counts: 7,132,223 retained, 3,823,428 compact, and
3,830,210 reuse including its control receipts. These count bytes supplied to
SHA-256, not physical device reads; the OS may serve them from cache.

Measurements include import/preflight overhead, use one ordered trial per mode,
and are affected by OS caching/OneDrive. RSS is each preparation child's lifetime
high-water mark; the separate PyTorch import-probe child's memory is excluded.
Disk measurements sum attempt-local file lengths at phase boundaries and final
state, not allocated/compressed clusters or whole-volume deltas. Tiny status-file
temporaries between samples may be missed. Shared generated input (about 36 MiB)
is reported separately and is not counted again per cache/reference.

These were synthetic data-preparation and resource measurements, not
model-performance benchmarks; neither trial used real data or trained models.
The raw machine-readable receipts are retained locally because they contain
machine-specific absolute paths and are excluded from the public repository.

## Interruption, cleanup and limits

- In-place writes affect only a newly reserved attempt. A partial normalized map
  is never READY and must not be resumed. Restart from the unchanged source under
  a new ID. Maps/readers close on normal completion and failure.
- Normal scratch promotion removes the redundant raw filename through a guarded
  rename; an existing features.npy target fails without overwrite. Persistent
  Windows locks fail closed after a bounded retry, preserving diagnostics.
- Historical/completed/failed caches, input fixtures and benchmark reports are not
  automatically deleted. References share payloads but do not own or garbage-collect
  them. No recursive cleanup or hard links were introduced.
- Reuse is allowed only for exact plan compatibility, never for different training
  IDs, column order, frozen policy or dataset. Repeated source hashes and full cache
  hashes still incur bounded I/O; a worker fleet does not trust a persisted success
  flag instead of verification. OS write-denying leases/verification services are
  not implemented and no weaker stat-based shortcut was substituted.
- Full IEEE-CIS RSS/runtime are still unmeasured. Metadata and key history remain
  proportional to node/key counts; resource checks are boundary-based, not OS quotas.
  Real activation and experiment execution remain unapproved and disabled.
