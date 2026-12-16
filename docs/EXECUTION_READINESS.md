# Execution readiness: frozen IEEE-CIS plan

Reviewed 2026-11-11 (Asia/Calcutta).

**Decision: NOT SAFE TO LAUNCH NOW.** The disk adapter and isolated workers passed
synthetic validation. No IEEE-CIS feature preparation or training was executed.
Training is not authorized, and real-data workers remain disabled in code.

## Current gates

| Check | Actual result |
|---|---|
| Frozen plan/ID lists/column list | Unchanged; all committed hashes verified |
| Full test suite | **108 passed**, 0 failed/errors/skipped, 115.28 seconds |
| Adapter/resource tests | 43 cases, synthetic data and injected failures only |
| Original baseline | **16 matched**, 0 changed/missing |
| Protected raw data/artifacts | **21 files unchanged**, including large GraphSAGE arrays |
| Registry | 20 records; **143 referenced artifact hashes verified** |
| Legacy records | All four byte-identical to the staged originals |
| PyTorch import | Success: **2.14.1+cpu**, CUDA build absent |
| Available RAM | **3.03 GiB**; frozen launch minimum is **4 GiB**: **BLOCKED** |
| Free disk | **224.08 GiB**, above frozen **5 GiB** launch gate |
| Real-data training | Unapproved and deliberately disabled: **BLOCKED** |

Current machine-readable evidence: `reports/generated/resource_optimisation_readiness_20261111.json`.
Previous review evidence is preserved in `reports/generated/adapter_review_20261111.json`.
Prior implementation evidence remains in `reports/generated/disk_adapter_readiness.json`.
Memory is a point-in-time observation, not a reservation. Fresh-process PyTorch
import, disk and memory checks must pass again in the actual future launch context.

## Implemented and verified

- Pinned frozen-manifest SHA-256:
  `4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f`.
  ID arrays, complete membership and numeric feature-list hashes are checked before
  ingestion. The original plan and its policies were not edited.
- Chunked CSV ingestion with explicit dtypes/usecols, complete ID/timestamp checks,
  and disk-backed float32 raw/normalized arrays. Shuffled rows and changed CSV column
  order preserve the correct mapping. Unknown/missing/duplicate IDs, altered times,
  wrong schemas and source changes fail closed.
- Per-column training-only preprocessing, bounded transform blocks, read-only shared
  feature maps. Outer label strings are never parsed for training; poison-label
  mutation leaves caches and all four models' predictions unchanged.
- Strictly earlier graph construction, tied-time batching, missing-key isolation,
  saved node-ID mapping and verification of every stored edge. GraphSAGE control
  receives no neighbours for either training or scoring.
- Exactly 50 streamed SGD passes and 2 neural epochs; predeclared seeds 13/29,
  architectures, optimizers and 0.5 thresholds. No outer-label tuning or selection.
- One fresh subprocess per model. Batched inference, checkpoint reload comparison,
  persisted prediction ID/time/split/score/alert checks, source snapshot and policy
  hashes. Real-data worker activation has no bypass flag.
- Initial and runtime resource checks; resource overrides/fault hooks are rejected
  for real preparation. Insufficient RAM/disk, excessive RSS and torch import failure
  prevent acceptance of outputs.
- Interruption at ingestion/transform/graph/sealing stages, a hard-killed preparation
  process, cancelled workers, incomplete output rejection and new-ID recovery tested.
  Corrupted caches, ID files and prediction files are rejected.

## Prior standalone synthetic validation (2026-11-10)

- Input: **320 generated rows**, 3 numeric features; deliberately shuffled source CSV.
- Selected cache: **51 train / 48 validation / 48 holdout** = **147 nodes**.
- Graph: **338 causal edges**; no-neighbour control: **0 edges**.
- Eight successful workers (four models x two seeds), each with its own process ID.
- Complete command wall time: **41.62 seconds**. Worker wall times **3.187-3.625 s**,
  including import/setup; measured worker peak RSS **350.7-356.4 MiB**; training VRAM 0.
- Successful bundle:
  `experiments/comparisons/20261110T165857Z-adapter-synthetic-031f/`.
- Eight new software-validation registry records use that ID as their prefix.
  These records contain no real-data or fraud-performance metrics.

The first standalone attempt under ID
`20261110T165809Z-adapter-synthetic-d11e` failed when Windows/OneDrive denied an
atomic state-file rename. The failed model state and worker log remain preserved;
no successful run was published from that attempt. A bounded retry for transient
status-file locks was implemented and tested. The fresh ID above completed without
overwriting or resuming the failed run. Persistent locks still fail closed.

## Remaining launch limitations

1. Obtain a separate explicit real-data training approval. This revision's worker
   refuses real bundles before constructing models. Any approved activation needs
   a reviewed real launch path using the frozen strict resource gates and independent
   evaluation/reporting phase; removing the guard alone is not sufficient.
2. Free enough RAM to pass the unchanged 4 GiB launch gate, then repeat preflight.
   No processes were terminated, dependencies changed or security policies altered
   to manufacture a passing gate.
3. Synthetic checks establish adapter correctness on small fixtures, not measured
   throughput or peak RSS for 258,786 x 377 real features. The frozen 1-2 GiB worker
   budget remains an estimate. Boundary-based checks are not an OS hard-memory quota.
4. Recovery restarts under new IDs; optimizer/partial-cache resume is unsupported.
   A dataset `READY` seal does not mean the entire experiment is complete. Model
   completion and all-requested-worker verification are separate gates.
5. The historical holdout has already been reported, and anonymous feature timing
   assumptions cannot be independently established here. Do not claim pristine
   external evaluation or production readiness.

The reviewed adapter, tests and documentation are included in the adapter review
commit on `phase1-experiment-foundation`. The frozen ID lists, manifest, baseline
tag, original models, raw CSVs and legacy records remain intact.


## Review fixes and IEEE-CIS scale assessment (2026-11-11)

- Added deterministic mapping/CSV-reader closure on success and failure, including
  when callers retain an exception traceback. Raw and normalized feature mappings
  close before graph construction, avoiding retention of both dense mappings during
  graph work. Worker and verification mappings also close explicitly.
- Prediction verification reads at most 10,000 rows at a time, using bounded ID
  lookup/seen arrays rather than a full DataFrame, Python ID sets and indexed copy.
  Duplicates across chunks and ID/time/split/score/alert mismatches are rejected.
- New cache format v2 includes a byte-identical frozen membership copy and verifies
  every selected node's ID/timestamp/split in chunks. A deliberately re-sealed wrong
  ID or timestamp mapping fails semantic verification. Historical v1 bundles remain
  readable and were not rewritten/upgraded.
- Model state is VERIFYING until checkpoint/prediction verification succeeds; only
  then is COMPLETE published. Failed validation stays FAILED, with diagnostics.
- A 377-column synthetic fixture validates the real-width transform path without
  real transactions or a full-size allocation. It verifies mapping closure before
  graph work. This is not a measurement of full-size IEEE-CIS peak RAM or runtime.
- In-memory census/index arrays scale with node count; graph history scales with
  unique card1 keys and at most four neighbours each. Per-batch data are not appended
  indefinitely. Avoided constructing a throwaway deque on every repeated key.
- At the frozen dimensions, two dense files occupy about 744 MiB. Metadata, graph,
  source snapshots and the frozen membership copy bring retained cache storage to
  roughly 0.8 GiB per completed or late-failed attempt, plus worker predictions.
  Failed attempts are deliberately retained; there is no automatic destructive
  cleanup. Check free space and archive intentionally before repeated attempts.
- Whole-bundle cryptographic checks reread raw/normalized maps. Eight workers and
  their verification calls can require about 20 GiB of integrity reads before extra
  audits. This is bounded disk I/O overhead, not an in-memory feature-table copy;
  include it in future runtime measurement, especially with OneDrive/Windows locks.
- Resource checks remain boundary-based, not OS quotas. Anonymous feature timing,
  actual large-scale RSS/runtime, intermittent PyTorch policy blocks and reviewed
  real-launch activation remain limitations. Frozen experiment policies are unchanged.


## Resource optimisation and preparation-only measurements

All measurements below use generated transactions. No IEEE-CIS preparation,
real-data experiment or model-training benchmark was executed; no real runner
was activated. The full regression suite retains its existing synthetic smoke tests.

- New v3 caches fit all train-only statistics first and normalize only their own
  unsealed scratch map in place, then close and safely rename it. This removes the
  duplicate dense raw map from peak and retained disk usage. Historical caches are
  unchanged; retained-raw diagnostic mode is available only for new attempts.
- Verified reuse creates a new reference record, copying zero array payloads. Every
  reference use freshly verifies the full cache SHA-256 inventory and semantics.
  Original dataset fingerprints are also checked on new reference creation. No
  stat/mtime shortcut or persistent positive hash cache was introduced.
- Removed duplicate hashing of membership/column-list files within a single full
  verification pass; the already-computed inventory digest is used for that pass.
- Controlled fixture: 5,000 rows x 377 columns; 694 training, 750 validation and 750
  holdout rows. Separate preparation processes; zero models trained/scored by the
  benchmark. All measured layouts/trials produce identical normalized-feature hashes.

| Mode | Preparation wall s | Peak process RSS MiB | Peak/final logical storage MiB |
|---|---:|---:|---:|
| Retained raw + normalized | 3.459387 | 97.9 | 6.802 / 6.802 |
| Compact in-place | 3.527888 | 97.8 | 3.647 / 3.647 |
| Verified reference reuse | 2.000913 | 76.8 | 0.000485 / 0.000485 |

Observed peak/retained cache storage is about 46% smaller; a reuse attempt adds
508 logical bytes. The existing roughly 0.8 GiB real-size estimate becomes roughly
0.4 GiB per unique compact cache, with only a small reference per reuse attempt;
these dimensional estimates have NOT been validated by real-data preparation.
Shared fixture storage is reported separately. Logical file bytes exclude filesystem
allocation/compression overhead; phase sampling can miss tiny status temporaries.
RSS excludes the separate torch-import probe child. Timings include import/preflight,
use one ordered trial per mode and are affected by OS caching; no real-data speedup
or statistically significant retained-vs-compact RSS improvement is claimed.

The first intermediate benchmark (retained scratch was discarded after a separate
normalization map) is preserved, alongside the final in-place trial. Failed/partial
attempts remain rejected; restart under new IDs. No historical cleanup or deletion
was executed. References do not garbage-collect canonical caches; removing a source
cache invalidates its references.

Final full suite: **108 passed**, no failures/errors/skips, two existing warnings.
Tests cover reference reuse without copies, unchanged historical caches, same-size/
same-timestamp corruption, fresh payload hashing on every reuse, incomplete outputs,
wrong-plan rejection, scratch promotion collision and zero benchmark model training.
The frozen 4 GiB/5 GiB thresholds remain unchanged and are still blocking real launch.

See `RESOURCE_OPTIMISATION.md` for the synthetic data-preparation resource-test
summary. Raw benchmark receipts are retained locally and are not model-performance
results; they contain machine-specific paths and are excluded from the public tree.
Full IEEE-CIS RSS/runtime, repeated full-hash I/O, boundary-only resource
enforcement, canonical-cache lifetime management and separately approved real-launch
integration remain limitations.
