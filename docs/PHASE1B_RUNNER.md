# Phase 1b: synthetic fair comparison runner

This runner verifies software on generated synthetic transactions. Its scores are
not evidence of real fraud-detection performance. No IEEE-CIS training was run.
There is no raw CSV loading flag, automatic adaptation, or deployment step.

## Run in PowerShell

From the project root, without installing dependencies:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -m fraudshift.experiments synthetic-compare --rows 600 --config configs/fair_synthetic.json
```

This generates 600 artificial rows and runs four models sequentially for each of
two seeds on CPU, with one PyTorch thread. At most 5,000 synthetic input rows are
accepted. The Python API additionally requires `frame.attrs['synthetic'] = True`;
this is a caller declaration, not independent proof of a dataset's origin. The
command-line interface accepts generated data only. Real-data support is deferred
until approval and memory-aware implementation review.

## Split and label isolation

The full input's distinct timestamps define the existing shared 70%/15%/15% rule.
Equal timestamps stay together. Hash sampling thins only the training partition;
validation and holdout retain all IDs. Input rows are canonically ordered by
TransactionDT and TransactionID. Split construction receives no labels.

The latest user safeguard prohibits **both** outer validation and holdout labels
from selecting models or thresholds. This supersedes the earlier proposed
validation-based threshold selection. The implemented protocol uses a predeclared
threshold of 0.5 and fixed epochs/hyperparameters, with no early stopping, search,
or threshold optimization. No inner split is needed. All selected training IDs
contribute to fitting in every model. Evaluation labels enter only post-prediction
reporting. Changing them cannot change split IDs, preprocessing, graph, weights,
thresholds or predictions; mutation tests check this directly.

## Model and preprocessing contracts

| Adapter | Input and fit | Other differences |
|---|---|---|
| SGD | Common numeric array | SGD log loss, balanced class weights, own fixed solver settings |
| MLP | Common numeric array | Existing MLP architecture; weighted BCE, AdamW, fixed epochs |
| GraphSAGE | Common numeric array plus causal neighbours | Existing two-layer GraphSAGE, weighted BCE and AdamW |
| GraphSAGE no-neighbour control | Same GraphSAGE architecture with zero edges | Same seed, initialization, training IDs, epochs and optimizer settings |

Primary columns are explicitly allowlisted: TransactionAmt, signal, TransactionDT.
TransactionID, label, graph key and unexpected columns are never auto-selected as
features. Optional TransactionDT omission is recorded in configuration. All four
models share train-only finite-value median imputation, means, scales and float32
transformation. All-missing training columns use median 0; constant columns use
scale 1. Evaluation data do not choose numeric types or fit parameters.

All models use class weighting derived only from selected training labels.
SGD uses `max_iter=100` as an upper bound and `tol=1e-3` training-loss
convergence stopping; it does not guarantee exactly 100 passes. Neural training
runs exactly the configured epochs. Neither uses outer evaluation labels to stop.

SGD's balanced weighting and neural positive-class weighting have different
normalization and optimization behaviour; this is documented rather than called
an identical training algorithm. Dropout differs between MLP and GraphSAGE. SGD's
legacy categorical pipeline remains unchanged and is not part of this profile.

## Graph contract

Graph construction accepts only TransactionID, TransactionDT and card1 metadata.
The exact-value card1 relation is a dataset proxy, not a confirmed account identity.
Missing keys have no edges. Every stored neighbour must have a strictly earlier
timestamp: no self, tied-time or future connections. Construction validates this.

Only sampled training rows and all evaluation rows are nodes. Discarded training
rows provide no context. Earlier validation/holdout **features**, never labels,
can provide chronological graph context. This is a prequential feature-visibility
protocol, not a frozen training-history-only graph. Graph edges and node IDs are
persisted. The no-neighbour control retains the architecture but supplies empty
CSR arrays to both training and prediction.

## Outputs and replay

- `experiments/comparisons/<unique-id>/`: input fixture, complete ID membership,
  split manifest/hashes, preprocessing parameters, graph arrays/policy, actual
  source snapshot/hashes, Git commit/status, environment versions, configuration,
  and final summary. This includes source bytes when the worktree is uncommitted.
- `experiments/runs/<unique-id>-<seed>-<model>/`: checkpoint, ID-keyed predictions
  for train/validation/holdout, alignment receipt and immutable registry record.
- Registry records hash their input/config/split/preprocessing/graph/checkpoint/
  prediction artifacts. Actual source hashes are embedded in the source record.

New directories are reserved exclusively before writing; existing IDs fail rather
than overwrite. Baseline artifact locations are never output paths. A failed run
can leave an incomplete reserved directory; rerun with a new ID. The summary is
written only after all models succeed. Replay uses the saved input/configuration
and matching source snapshot/environment, generating new IDs and output paths.
Bitwise cross-platform/PyTorch-version reproducibility is not promised.

Every persisted prediction is reloaded and joined by TransactionID before metrics
are calculated. Duplicate, missing, extra, non-integer IDs or invalid scores fail.
Saved checkpoints and preprocessing can reproduce scores (tested on synthetic data).

Reported metrics include AP, ROC-AUC, precision/recall/F1, confusion matrix,
false-positive rate, alert volume, chronological slices and seen/unfamiliar/missing
card1 proxy slices. Single-class slices have undefined AP/AUC recorded as null.
No synthetic result selects a real-data training configuration.

## Resources and limits

Models run sequentially, CPU only, in bounded fixtures; VRAM allocated for training
is zero. Resource records contain wall time and process-lifetime peak RSS, not an
isolated per-model memory peak. Native Windows counters avoid a psutil dependency.
Torch thread count and deterministic-algorithm settings are restored afterward.

Before implementation, measured available system RAM was approximately 1.52 GiB
of 15.71 GiB. No full IEEE-CIS feature table is loaded by this workflow. Earlier
5-30 minute sampled and 10-60 minute full-data budgets were provisional, unmeasured
estimates; they do not authorize execution. A future real-data runner needs chunked
ingestion, memory-mapped arrays, memory preflight and separate approval.

Outstanding: real-data adapters, categorical comparison profile, internal-training
calibration if requested, larger epoch/neighbourhood ablations, memory preflight
for real data, and independent external/future temporal evaluation. The historical
holdout has already been reported and cannot be described as newly untouched.
