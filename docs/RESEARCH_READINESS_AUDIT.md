# Phase 1B research-readiness audit

Audit date: **2026-12-06, Asia/Calcutta**. Starting commit: **05e43ef** on
`phase1-experiment-foundation`. This is a read-only research/protocol audit plus
documentation; it does not authorize real-data preparation or training.

### Continuation snapshot (2026-12-08, Asia/Calcutta)

This continuation rechecked the unchanged checkout and did not run preparation,
training, evaluation, threshold tuning, or dependency/security changes. The
current commit remains `05e43ef`. A fresh `disk_adapter.preflight(...,
synthetic=False)` returned `ok: false` solely because available RAM was
**3,402,199,040 bytes (3.17 GiB)**, below the immutable 4 GiB launch gate.
Free disk was **252,417,015,808 bytes (235.03 GiB)** and passed. The fresh
disposable-process PyTorch probe succeeded with **2.14.1+cpu**,
`cuda_build: null`, `import_ok: true`; this does not clear the historical
intermittent Windows Application Control/WinError 4551 risk. A read-only
`nvidia-smi` query found an RTX 3050 Laptop GPU (6,144 MiB total, 6,002 MiB
free, 0% utilization, driver 581.86), but the frozen protocol is CPU-only and
does not use it. CIM memory queries were access-denied; the adapter's resource
API is the authoritative available-RAM measurement used for the gate. The
pinned manifest hash was rechecked as
`4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f` and
`git diff --check` passed. Readiness remains **BLOCKED**; no real-data
preparation may start until the RAM gate and reviewed real launch path are
cleared.

## Decision

**Do not launch the four-model real-data comparison yet.** The frozen input assets
are intact and the Windows-native preparation implementation exists. Today's
PyTorch import and tiny CPU forward checks passed without environment changes.
However, the strict real-data preflight failed the **4 GiB available RAM gate**;
there is **no READY real-data cache** and **no approved real-data worker/orchestrator
and independent reporting integration**. Full-size preparation resources and neural
training/backward execution were not measured by this audit.

The frozen execution-plan document is a historical approved specification: its
statements that an adapter does not yet exist and its old resource observations
are superseded by implementation/evidence described here. It was not edited.

## 1. Evidence collected and scope

New local evidence directory:
`reports/generated/research_readiness_20261206T162756Z/`.

| Receipt | Actual operation |
|---|---|
| `environment.json` | Existing `disk_adapter.preflight`, strict real gates, one disposable-process import probe; no preparation |
| `cpu_forward_smoke.json` | Separate CPU-only process, eight generated rows x 377 inputs; untrained MLP/GraphSAGE/control forward passes; no fitting, backward pass, checkpoint or prediction-file writes |
| `hardware.json` | Read-only CPU registry, logical CPU count, NVIDIA query and installed-package metadata observations |
| `resources_after_tests.json` | Fresh native resource-only follow-up; no additional import probe |
| `integrity.json` | Baseline/protected file hashes, full frozen-plan validation, source CSV hash/header, registry validation and cache inventory |
| `regression.xml` | Current independent test suite: **143 passed, 0 failed, 0 errors, 0 skipped**, 44.327 seconds |

Tests used `--without-torch -p no:cacheprovider`: five runtime cases were deselected
and two neural-only modules excluded. The forward check is additional narrowly
scoped evidence, **not** a replacement for those neural regression tests. Existing
tiny synthetic SGD fixtures in the independent suite ran only in temporary test
directories; no real-data preparation/training or new comparison was executed.
Two existing warnings remain: Starlette/httpx deprecation and tiny-fixture SGD
convergence. No packages, Windows settings, Defender, WSL or Ubuntu were changed.

## 2. Frozen protocol and required artifacts

Specification: `docs/IEEE_CIS_EXECUTION_PLAN.md`. Machine manifest:
`docs/IEEE_CIS_PLAN_MANIFEST.json`; pinned in
`src/fraudshift/experiments/disk_adapter.py:27`.

Manifest SHA-256, verified unchanged:
`4abb4f46655218dbb4764bc5baf2eef7adc759001d3258ad85d5e101e559741f`.

### Exact data, IDs and splits

Only `data/raw/ieee_cis/train_transaction.csv` is a comparison input: **590,540
rows**, **683,351,067 bytes**. Its SHA-256 passed:
`3a5c83ab6b3cc13dcabe5ffa9f522307fd5f7f7b6e6f6a60c32284ca6283d642`.
The other four raw CSVs remain preserved; competition test/identity data do not
enter this trial. The current header has 394 columns and all 377 prescribed
numeric feature names are present. A header/hash check is not a full CSV dtype or
selected-label preparation run.

Split ID: **d5c80af4564cee0e**, chronological distinct-timestamp 70/15/15 rule;
ties stay together. Sampling happens after splitting using stable TransactionID
hash modulo 5. The exact saved arrays, not endpoint ranges or a new random split,
are authoritative.

| Set | Rows | Definition / file under frozen asset directory |
|---|---:|---|
| Full training period | 414,446 | TransactionDT <= 10,452,942; `train_full_ids.npy` |
| Common selected training | 82,692 | Full period and stable ID hash modulo 5 == 0; `train_ids.npy` |
| Validation | 88,013 | 10,452,942 < TransactionDT <= 13,179,647; `validation_ids.npy` |
| Holdout | 88,081 | TransactionDT > 13,179,647; `holdout_ids.npy` |

Frozen asset directory:
`_phase1a_safety_20261109T073201Z/ieee_cis_execution_plan_v1/`.
All four binary ID-file hashes, counts and exact contents passed; the full
590,540-row `transaction_ids.csv` membership hash, canonical order, per-ID times,
split/subset assignments and split manifest were recomputed and verified by
`disk_adapter.load_plan`. No fraud labels were loaded for this metadata audit.

Sorted int64 ID-content hashes:

- Train: `f7f754d37e7eec77e74dd7c004aec78b5b43f9105a2fd3e6db246c70d4f6b442`
- Validation: `86962f0e34e30d630c18ab4b4223c20fb10203e1572959045ccae0d3cc8313cb`
- Holdout: `9320c363bf3892330832a18cd42493afae2c1c7c77848776fbf6ffcdec994945`

The ordered `feature_columns.json` hash also passed:
`14d8728f7178c66b804cf6a99087d7a5e0354ac604288975d0ad9ffa0b26973b`.
Its 377 columns exclude TransactionID, isFraud and card1; TransactionDT is retained.

### Fixed model contract

Two seeds, **13 and 29**, four models each: **eight planned runs**, sequential,
one CPU thread, threshold **0.5** throughout. No early stopping, threshold tuning,
model/seed selection or hyperparameter search using either outer label set.

| Model | Frozen duration / settings | Common inputs |
|---|---|---|
| SGD logistic | Exactly 50 shuffled deterministic passes, alpha .0001, balanced training-only class weights, `partial_fit`, no tolerance stopping | Same 82,692 training IDs and ordered float32 features |
| MLP | Exactly 2 epochs, hidden 16, batch 64, dropout .15, AdamW lr .001 / weight decay .01, training-only positive BCE weight | Same IDs/features/preprocessing |
| GraphSAGE | Same neural settings; two layers, max incoming neighbours 4, fanout 2 | Same IDs/features plus strictly earlier selected-node feature context |
| GraphSAGE no-neighbour | Same architecture, seed, initialization, optimizer, training order and duration; empty CSR for fit and inference | Same IDs/features/preprocessing, zero graph context |

All four are designed to consume the **same saved normalized feature map** and
training-node/label arrays. The disk adapter fits finite-value medians, means and
scales exclusively on selected training IDs. All-missing columns use 0; constant
columns use scale 1. Float64 statistics/block arithmetic are written to float32
outputs. Validation/holdout features use those fixed parameters. Frozen policies
do not require reusing legacy categorical SGD preprocessing or historical GNN maps;
those are specifically excluded from the new trial.

GraphSAGE intentionally receives additional relationship information through
card1-based edges; equal feature columns do not mean equal information content.
The no-neighbour control is required to measure that contribution. SGD balanced
weight normalization and neural positive-weight BCE differ as declared; this is
not equal-compute training or a comparison of optimally tuned architectures.

### Integrity and preservation result

- **16/16 original baseline manifest hashes passed**, including both large GNN
  `.npy` artifacts. Original checkpoints are preserved references, not initialization
  or preprocessing inputs for the new trial.
- **133 protected files** match the application-verification protection snapshot:
  raw CSVs, models/artifacts, historical runs, frozen assets/configuration, dependency
  files, `.vscode/` and `demo_transactions.csv`.
- Registry: **20 records**, including **4 legacy imports**, validate; **143 artifact
  references** resolve to **87 unique files**, each verified against its saved hash.
  There is no newly completed real IEEE-CIS four-model comparison.
- No canonical **READY non-synthetic cache** was found in the comparison-cache
  inventory. Existing synthetic caches/records were not relabelled or reused as real.
- `main` and `v0.1-baseline` target remain `c0b6f4e`; baseline tag object remains
  `7b434b7`. Existing backup ZIP is present; its archive CRC was not rerun here.

## 3. Current Windows/runtime/resource findings

Read-only observations around 21:57–22:01 IST; available resources fluctuate.

| Resource | Observed | Frozen requirement / conclusion |
|---|---|---|
| CPU | Intel Core i5-12450HX; 12 logical CPUs | One CPU thread per sequential worker; CPU model read from registry. Physical core count was not established because CIM queries were access-denied. |
| Physical RAM | 15.71 GiB total | Total installed RAM is not the launch gate. |
| Available RAM | 3.02 GiB at strict preflight; 3.23 GiB after tests | **FAIL: requires >=4 GiB before launch**. Do not lower the gate or substitute page-file capacity. |
| Free disk on project volume | About 230.23 GiB at preflight; 230.20 GiB after tests | PASS: >=5 GiB launch gate. Not all free space is reserved for this run. |
| Preparation/audit process RSS | About 71.4 MiB in preflight process | Not a full-size preparation or training peak measurement. |
| Physical GPU | NVIDIA RTX 3050 6GB Laptop GPU, driver 581.86 | 6,144 MiB total / 6,002 MiB free, 0% utilization at query. Hardware presence is distinct from framework support. |
| PyTorch | `2.14.1+cpu`, CUDA build null; CUDA unavailable | CPU-only frozen protocol; zero required training VRAM. No CUDA installation or GPU conversion proposed. |
| Existing packages | Python 3.10.11, numpy 2.2.6, pandas 2.3.3, sklearn 1.5.1 | Existing environment unchanged. Package metadata labels torch 2.14.1; imported build identifies +cpu. |

The real running gates in `disk_adapter.preflight` remain **>=2 GiB available
RAM**, **>=512 MiB free disk**, and **worker RSS <=2 GiB**. They are boundary checks,
not OS-enforced memory reservations/quotas; an allocation can peak between checks.
The 4 GiB / 5 GiB initial gates remain unchanged. No processes were terminated to
force passing observations.

### What is and is not blocking PyTorch

Historical receipt `reports/generated/ieee_preflight_20261113_blocked.json` records
the exact failure: **OSError WinError 4551**, “An Application Control policy has
blocked this file,” while loading `.venv/Lib/site-packages/torch/lib/torch_python.dll`
**or one of its dependencies**. Older readiness reports also record intermittent
successful imports. This is a Windows DLL/code-integrity failure, not evidence
that Linux/Ubuntu is required, CUDA is missing for CPU work, or raw data is corrupt.

**Today the ordinary import succeeded.** A second, explicitly separate synthetic
CPU forward-only smoke check also succeeded: MLP, GraphSAGE and empty-edge control
accepted 377 inputs and returned eight finite logits each. Graph/control initial
state dictionaries matched under seed 13. No backward pass, optimizer step, saved
neural checkpoint replay or full training worker was tested.

Thus there is **no reproduced current PyTorch import/forward blocker** in these
two fresh processes. It would be incorrect to continue labelling execution as
permanently blocked, or to infer reliable eight-worker training from these checks.
Fail closed on any renewed policy error; retain the exact traceback and attempt
identity. Bounded CodeIntegrity event samples (3077/3033 over the last 30 days)
did not expose a matching torch/python event. The exact rejecting policy identity
and any dependent-DLL identity remain **unresolved**; no SAC-versus-other-policy
attribution or repair is established. No security settings were inspected for
modification, changed, bypassed or “fixed.”

### Can preparation run on Windows without environment changes?

**The implementation is Windows-native and its synthetic preparation/recovery
tests pass. Current real execution is not cleared:** its existing initial preflight
fails RAM before output reservation. No real preparation was attempted in this
audit. Existing `prepare_dataset(..., synthetic=False)` uses native resource APIs,
chunked pandas reads, numpy memmaps, explicit Windows mapping closure, bounded
atomic-state rename retries and source hashing. It requires a successful PyTorch
import preflight even though its own numerical preparation is numpy-based.

The CLI intentionally exposes only `preflight` and `inspect`; it is not an approved
real preparation launch command. A reviewed preparation-only invocation/entrypoint
is needed when resources and authorization permit. Passing a future preflight
would establish only readiness to attempt preparation, not successful parsing,
graph construction, resource compliance or a READY cache.

## 4. Resource expectations and scale limits

- Selected matrix: **258,786 x 377 x 4 =390,249,288 bytes**, **372.17 MiB** before
  the `.npy` header. Compact v3 normalization transforms only the current attempt's
  unsealed scratch in place and renames it; it avoids a second dense retained map.
  Dimension-based cache estimate is **roughly 0.4 GiB**, not a real-data measurement.
  Retained-raw diagnostic mode needs approximately twice the dense disk payload.
- Additional arrays include per-node IDs/times/keys, split codes/train indexes,
  training labels, CSR pointers and capacity for at most 1,035,144 uint32 edges
  (about 3.95 MiB edge storage). Membership copies, source/config snapshots, logs,
  checkpoints and eight full prediction tables add storage. A **5 GiB free-space
  gate is still mandatory**, including for verified reuse references.
- CSV chunks are capped at 10,000 rows. Training statistics process one selected
  column at a time; normalization uses bounded column/block temporaries. Python
  metadata/index arrays scale with the full 590,540-row census; graph history scales
  with distinct nonmissing keys. Memmaps can become resident and count toward RSS.
- The frozen planning budget is **1–2 GiB RSS per sequential worker**, not measured
  full-scale peak. Batch-64/fanout-2 graph feature gathering is bounded at roots,
  first hops and second hops; do not replace it with full-table tensors.
- Source fingerprinting happens before and after preparation; two CSV parsing
  passes also traverse the source. Expect roughly four source-length traversals
  (about 2.55 GiB of logical source bytes) plus feature/cache/verification I/O.
  Every independent cache use rehashes all sealed files. No mtime-only trust cache.
- Prior synthetic-only 5,000-row / 377-column compact preparation measured **3.528 s,
  97.8 MiB peak RSS, 3.647 MiB logical cache storage**. Verified reuse copied no
  array payload. These are historical small-fixture observations, not full-size
  performance guarantees (`docs/RESOURCE_OPTIMISATION.md`).
- Frozen wall-time estimate is **5–30 minutes per seed**, **10–60 minutes for eight
  model runs**, plus preparation/reporting. It is **unbenchmarked**. SGD alone has
  1,293 batches/pass and 64,650 `partial_fit` calls per seed; Python/checkpoint/hash
  overhead and OneDrive file locking can materially affect elapsed time. Existing
  synthetic orchestration's 180-second timeout is not a real-run budget.
- Failed/interrupted attempts remain as diagnostics; recovery means a new ID and
  full restart, not optimizer or half-normalized-cache resume. No automatic destructive
  cleanup exists. Verified reuse requires the canonical cache to remain available
  and unchanged. OneDrive locks were previously observed and may recur.

## 5. Code-to-protocol audit and remaining integration blockers

| Contract | Evidence / current finding |
|---|---|
| Frozen plan, exact IDs and schema | `disk_adapter.load_plan` validates manifest pin, membership, ID files, cutoff/subset assignments and schema; current real metadata checks passed. |
| Shared train-only preprocessing | `disk_adapter.prepare_dataset` reads only selected training labels into training arrays and fits statistics on train_nodes. Synthetic tests mutate outer labels/features and reorder CSV chunks/columns. Same sealed features/preprocessing are mapped by all workers. |
| Causal graph and alignment | Adapter groups ties before updating key history, excludes missing keys, checks source_time < target_time; `verify_bundle` rehashes and checks per-ID frozen mapping and every CSR edge. `_batch_arrays` traverses that CSR for both hops. |
| Same primary training IDs | Worker reads one common train_nodes/training_labels map; per-seed numpy permutations are shared by construction. Real ingestion is not yet executed, so source-level compatibility is not a completed empirical comparison. |
| No-neighbour control | `disk_worker.train_worker` replaces both pointers and edges before training/inference; architecture/seed/initialization/training duration match GraphSAGE. Today's untrained initialization/forward smoke passed, earlier training evidence is synthetic only. |
| Durable predictions/checkpoints | `verify_predictions` streams ID/time/split/score/threshold checks; worker reloads saved checkpoints, writes VERIFYING before COMPLETE; synthetic interruption/corruption tests pass. |
| Real worker launch | **Blocked intentionally**: `train_worker` and `run_synthetic_workers` reject non-synthetic or >5,000-row bundles. Do not remove guards as an activation shortcut. |
| Correct resource gates for real workers | **Missing integration**: synthetic worker/orchestrator calls `require_resources(..., True)` and writes synthetic metadata. A distinct reviewed real path must enforce strict real gates in parent AND each worker; preserve current synthetic restrictions. |
| All four model dependencies | Worker imports torch and gnn/mlp even for SGD. No authorized torch-free SGD-only comparison exists. Existing application's legacy saved-SGD inference is a different capability. |
| Real publication and reporting | **Missing integration**: current publisher emits synthetic software-validation records. Independent reporting-only metrics exist in `evaluation.py`; there is no completed eight-run real orchestrator/outer-label joining/report publication path. |
| Cache reuse integration | `cache_reuse.py` verifies references freshly; references are preparation records, not worker inputs. Future orchestrator must resolve canonical cache and keep new run IDs separate. |

Existing `ExperimentRegistry.compare` formats records; it does not enforce
matching source hash, split ID, ordered feature/preprocessing hashes, graph
visibility protocol and all-eight completion on its own. The future real comparison
publisher must enforce those contracts explicitly. A failed/partial comparison
must not be presented as a valid result, even when individual worker files exist.

## 6. Methodological risks to declare before execution

1. **Time leakage:** anonymous IEEE features have undocumented event-time
   availability. Strict graph edges cannot prove all supplied features were known
   at authorization time. TransactionDT as a numeric feature may learn calendar
   drift; preserve it for this frozen trial and disclose the assumption.
2. **Outer-label isolation:** both validation and holdout labels must remain outside
   training, preprocessing, graph, threshold/epoch selection and all model/seed
   decisions. Current preparation tokenizes the label column as strings but only
   parses/persists selected training labels. Reporting may join outer labels only
   after all eight prediction sets and checkpoints verify. No threshold refit.
3. **Historical exposure:** published historical holdout results and limited
   provenance of common_holdout_comparison.json mean this is not a pristine external
   test. Do not regenerate its missing historical source or overwrite that report.
4. **Imbalance:** selected-training class counts are deliberately not computed by
   this audit. Preparation must require both classes and record selected-training
   counts/weights. Fixed 0.5 may have poor recall/precision; report it as specified,
   including AP, confusion counts, recall, precision/F1, alert rate and defined
   single-class handling. Do not improve the displayed threshold using outer labels.
   Different SGD/BCE loss normalization prevents a pure architecture-only inference.
5. **card1 is a proxy:** exact card1 equality is not verified common customer/card
   ownership, a money-transfer edge, or proof of collusion. Missing values create
   no edges; stable float64 parsing and uint64 hashing must be documented. Hashed
   keys have a theoretical collision risk; no raw-key census was run here. Edge
   counts/missingness/degree and temporal/seen/unseen coverage should be reported
   during authorized preparation/reporting without inventing relationships.
6. **Context visibility:** the frozen graph allows earlier validation/holdout
   **features**, never their labels, as later context. This is an online-visible
   feature-context protocol, not a strictly train-only graph at evaluation. Every
   first/second hop must be earlier. Discarded training-period rows give no context.
7. **Sampling and uncertainty:** the common 1-in-5 hash subset changes graph density
   and training support. Two seeds and short fixed durations are an initial controlled
   trial, not a convergence/equal-compute study. Correlated entity/time outcomes mean
   row-independent confidence intervals can mislead. Do not invent significance
   claims or silently add new selection/uncertainty policies to the frozen experiment.
8. **Ablation interpretation:** matched initial states and training order are required;
   graph context changes gradients and may alter stochastic dropout paths. Report both
   seeds and all four models; do not select the more favourable seed/control pairing.
9. **Operational reproducibility:** save source commit AND actual source hashes,
   versions, resolved configs, source/ID/split hashes, fitted preprocessing, seeds,
   graph mapping and no-neighbour policy. OneDrive mutations/locks, cache lifetimes,
   boundary-only resource checks and repeated integrity I/O remain operational risks.

## 7. Prioritized safe execution plan and acceptance gates

### P0 — Clear prerequisites without changing the experiment

1. Keep this audit and all immutable artifacts intact. Do not allocate real run IDs
   or relabel synthetic records during planning. Resolve the RAM shortage by ordinary
   user-managed workload scheduling/closing unneeded applications; do not disable
   security services or change the environment. Recheck >=4 GiB available RAM and
   >=5 GiB disk in the intended launch context. Prefer operational headroom above
   the minima; the hard thresholds remain unchanged.
2. Re-run the existing read-only preflight immediately before an authorized launch:
   `python -B -m fraudshift.experiments.disk_adapter preflight --root .` with
   `PYTHONPATH=src` and the existing `.venv`. Require import success in the actual
   worker context too. On any WinError 4551 or other policy failure, stop and record
   it; no repair, import-retry loop, Defender change, WSL or alternate environment.
3. Obtain explicit scope approval for reviewed real-launch implementation and, later,
   separate preparation/training execution. This audit neither activates a runner
   nor turns previous synthetic approval into real-data authorization.

### P1 — Implement and review the missing real launch/reporting path

4. Add a distinct frozen-plan real preparation/orchestration path while preserving
   synthetic guards. Enforce strict resource checks for parent/workers, sequential
   execution, fixed CPU/thread/model/seed/epoch/threshold settings, exclusive output
   reservation and appropriate declared operational timeouts. No scientific policy
   change or legacy artifact replacement. Snapshot source/config for each new attempt.
5. Integrate canonical-cache/reference resolution and full fresh hash/semantic checks.
   Make all eight planned outputs mandatory. Track INTERRUPTED/FAILED/VERIFYING/
   COMPLETE honestly; do not publish a successful comparison from a partial registry.
6. Implement independent reporting: verify checkpoint/prediction completion first,
   enforce exact dataset/split/feature/preprocessing/graph-policy compatibility,
   then read outer labels into an ID/time-validated reporting-only loader. Report
   both seeds and all four models under fixed 0.5, temporal and seen/unseen slices,
   class support and limitations. Write new reports only; keep legacy results separate.
7. Validate that path entirely on bounded synthetic data: identical IDs/order/values,
   outer-label mutation, future-feature isolation, tied/missing/future edge rejection
   at both hops, no-neighbour invariance, weights, exact pass counts, checkpoint
   reload, resource aborts, cancellation, same-size corruption, restart/new-ID rules,
   all-eight publication and no-overwrite. Rerun current tests and neural worker
   tests only in an authorized, naturally working runtime. Do not claim that today's
   forward-only check clears optimizer/backward training tests.

### P2 — Authorized real preparation only, still no model training

8. After review/approval and passing strict preflight, reserve a **new** comparison
   directory under `experiments/comparisons/<unique-ieee-id>/`. Stream the prescribed
   CSV into compact maps, retain frozen IDs and exact column order, fit training-only
   parameters and build the causal graph. No lowering subset/model/epoch settings
   to make a failing preparation appear successful.
9. Measure actual elapsed time, process peak RSS, live available RAM, peak/final
   logical and volume disk usage and integrity-read cost. Require final full SHA
   inventory plus semantic READY verification. Record training-only class balance,
   graph/coverage diagnostics and source fingerprints. Stop on threshold violation
   or lock/parse/alignment failures; preserve diagnostics and restart with a new ID.
10. Reverify baseline/raw/registry/frozen hashes and review measured readiness before
    requesting the explicit eight-run training go-ahead. If resources cannot meet
    the frozen gates, the result is blocked; any alternative environment or changed
    protocol needs separate authorization, not an improvised workaround.

### P3 — Separately approved eight-run comparison and independent report

11. Run seeds 13 and 29, all four prescribed models per seed, one process at a time,
    with new `experiments/runs/<comparison>-<seed>-<model>/` directories. Train solely
    on the 82,692 saved IDs, use the same read-only normalized map, save/reload every
    checkpoint and verify every ID/time/split/prediction before COMPLETE.
12. On any failure stop the comparison, preserve all partial outputs, and do not
    report a winner from the successful subset. Recovery never overwrites run IDs,
    checkpoints or baseline artifacts. Verify all eight before joining outer labels
    and publishing a new complete comparison summary and registry evidence.
13. Recheck preservation manifests, report measured CPU resources/runtime and all
    limitations, and leave application model defaults unchanged. No automatic model
    promotion and no tuning feedback into the same frozen holdout.

**Launch acceptance:** passing current resource/import gates + reviewed strict real
orchestration/reporting + successful measured/sealed real preparation + renewed
preservation checks + explicit training approval. None can be replaced by source
code presence, synthetic metrics, historical checkpoints or today's tiny forward pass.

### Continuation: reliability, orchestration and Git (2026-12-08)

Five consecutive disposable-process imports all exited 0 and returned
`2.14.1+cpu`, `cuda_build: null`, `import_ok: true`. No new WinError 4551 or
Code Integrity error appeared. Historical 4551 failures remain a blocker if
they recur; no retry loop, repair, reinstall or security-policy change was used.

`src/fraudshift/experiments/orchestrator.py` now provides a fail-closed
comparison coordinator. It requires both frozen seeds and all four models, runs
workers serially, records RUNNING/FAILED/INTERRUPTED/COMPLETE state, preserves
failed attempts, verifies every output, and atomically publishes
`comparison_report.json` only after all eight runs are COMPLETE. Real-data mode
still raises before worker launch; the existing synthetic-only worker guard and
resource gates are unchanged. Five targeted tests passed, including an actual
eight-worker synthetic run, cancellation/failure handling, all-eight contract
validation and real-mode refusal. Synthetic output is software validation only.

The broader `pytest -q --without-torch` regression run reached **147 passed,
1 failed**. The sole failure was the pre-existing probabilistic registry test
(`new_run_id` produced 19 unique IDs out of 20 because of its 16-bit token).
The focused registry-plus-orchestrator rerun passed **11/11**; no frozen
experiment artifact or runtime policy was changed to address that unrelated
flakiness.

Git diagnosis: `.git/index.lock` was absent, but `.git` and `.git/index` have
explicit write-deny ACL entries for the Codex sandbox identity. That caused the
documentation commit attempt to fail with `Permission denied`; no lock was left
behind and no Git metadata was changed. A commit requires a context with write
permission to `.git`, without staging `.vscode/` or `demo_transactions.csv`.

### Read-only preflight and ID reliability (2026-12-08)

`new_run_id` now uses a locked process-local monotonic counter and issued-ID set;
the registry still refuses immutable-record overwrites, preserving compatibility
with all historical IDs. The former probabilistic 16-bit collision test is fixed,
with a concurrent 200-ID regression test.

The new command
`python -m fraudshift.experiments --root . research-preflight --torch-attempts 3`
checks required dataset/artifact paths and output-directory permissions without
writing, validates the frozen manifest and full dataset hash, checks exact model,
seed and chronological split policy, repeats PyTorch imports, and enforces the
4 GiB/5 GiB gates. Current result: **BLOCKED**. Available RAM was
2,807,144,448 bytes (2.61 GiB); free disk was 254,141,042,688 bytes (236.65
GiB). All three PyTorch probes passed (`2.14.1+cpu`, CPU-only), and the command
reported `training_started: false` and `artifacts_modified: false`.

Focused orchestration/registry/preflight tests passed **14/14**. The full
non-PyTorch suite passed **151/151**; only the existing Starlette/httpx and tiny
SGD convergence warnings remain. No frozen protocol, historical result,
checkpoint, ACL or Git lock file was modified.
