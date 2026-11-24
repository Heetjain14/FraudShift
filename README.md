# FraudShift

FraudShift is a local research and learning project for detecting online-payment fraud under time change and unfamiliar entity values using IEEE-CIS Fraud Detection. It does not include the dataset. Raw files remain under `data/raw/ieee_cis/` and are excluded from Git. All reported model metrics are from labelled training data; competition test data is never treated as labelled evaluation data.

## Architecture

- `src/fraudshift/audit.py`: inventories expected CSV files, schema, missingness, labels, timestamps, identifiers, and suspicious feature names. Suspicious-name matches are review warnings, not proof of leakage.
- `src/fraudshift/baseline.py`: chunked deterministic sampling, chronological split, train-only preprocessing, and class-weighted SGD logistic reference.
- `src/fraudshift/mlp.py`: compact CPU PyTorch MLP with numeric predictors, training-only median imputation and standardization, and validation-only threshold selection.
- `src/fraudshift/gnn.py`: full-row, two-layer causal mean GraphSAGE with disk-backed features, CSR history edges, mini-batch neighbor sampling, validation threshold selection, and final chronological holdout evaluation.
- `src/fraudshift/posthoc.py`: scores already-saved checkpoints to add temporal, calibration, alert-budget, and card1 seen/unseen diagnostics. It does not train or change thresholds.
- `src/fraudshift/scoring.py`, `app.py`: CSV scoring helpers and Streamlit review interface.
- `configs/default.yaml`: seed, paths, sample, split, and model settings. `tests/`: synthetic audit, split, leakage, scoring, and model smoke tests.

The classical baseline and MLP read only `train_transaction.csv` and use a deterministic 1-in-5 sample. The GNN reads all eligible rows from that same labelled transaction file in bounded 10,000-row chunks. All three use chronological splits by distinct `TransactionDT`: 70% train, 15% validation, remainder final holdout; equal timestamps remain together. Preprocessing fits on training rows, thresholds use validation F1, and final-holdout labels are evaluated only after model selection. Competition test files are not read as labels.

The baseline excludes `TransactionID` and `isFraud`, but retains `TransactionDT`. Its other fields, especially anonymized `C*`, `D*`, and `V*`, require provenance/availability review; the code cannot certify them leakage-free. The MLP uses numeric columns only, which includes numeric-coded fields. Identity data is not joined.

## Windows setup (PowerShell)

Python 3.10 is recommended. With the supplied local IEEE-CIS files already placed in `data/raw/ieee_cis/`:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e ".[dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest
fraudshift audit
```

`requirements.txt` lists the runtime, GNN, and app dependencies. Scikit-learn is pinned to **1.5.1** because the saved SGD joblib artifact records that version; loading scikit-learn pickle artifacts across versions is unsupported. Keep the saved model and its matching scikit-learn version together. The torch check follows installation because the commands above create a clean environment. For an existing environment with a working CUDA-enabled torch installation, activate and check it before installing anything. For a new CUDA environment, select and install the desired PyTorch Windows/CUDA build using the official selector before installing the remaining requirements; do not replace a working build blindly. The previously checked environment had PyTorch `2.11.0+cpu` and CUDA unavailable to PyTorch, although the RTX 3050 was visible to `nvidia-smi`; the completed GNN therefore ran on CPU. FraudShift does not download the dataset. Generated models, reports, caches, and raw data are ignored by Git.

## Training and analysis commands

Each training command starts one experiment and is not run automatically:

```powershell
fraudshift baseline --data-dir data/raw/ieee_cis --output-dir artifacts/baseline --config configs/default.yaml
fraudshift mlp --data-dir data/raw/ieee_cis --output-dir artifacts/mlp --config configs/default.yaml
fraudshift gnn --data-dir data/raw/ieee_cis --output-dir artifacts/gnn --config configs/default.yaml
```

The classical model is `artifacts/baseline/baseline_model.joblib` with `baseline_evaluation.json`. The MLP checkpoint and report are `artifacts/mlp/mlp_model.pt` and `mlp_evaluation.json`.

The GNN writes `gnn_model.pt`, `gnn_preprocessing.json`, `gnn_config.json`, and `gnn_evaluation.json` under `artifacts/gnn/`. It also saves disk-backed inference context: normalized numeric node features, card1 hashes, event times, and CSR neighbor arrays. These derived files are large and are Git-ignored. App scoring accepts only transactions strictly later than the saved graph context.

### GNN design

Each transaction is one node. Numeric transaction columns (378 in the observed file) form its features, excluding `TransactionID` and `isFraud`; median imputation and standardization are fit only on the training period. Exact, non-missing `card1` values form candidate links; `card1` is treated as a proxy relationship, not a verified account identity. Each node links only to up to eight most recent prior transactions with the same value. The bounded single relation avoids high-degree hubs; missing identifiers are skipped. No self-loops, duplicate relation paths, labels, or same-time edges are added.

Two mean-aggregating GraphSAGE layers use fanout mini-batches. For every target, both hops only traverse strictly earlier event times. Validation and holdout nodes may receive feature messages from earlier periods, but they cannot send messages into earlier nodes. Only training labels contribute to gradients; positive-weighted binary cross entropy handles imbalance. The classifier threshold comes from validation F1.

Post-hoc diagnostics on those saved models, with no fitting, are generated by:

```powershell
fraudshift analyze --data-dir data/raw/ieee_cis --output artifacts/analysis/posthoc_evaluation.json --config configs/default.yaml
```

This report is deliberately separate from the original experiment reports. It verifies that the saved checkpoints reproduce their original headline test metrics, then adds Brier score, quantile calibration deciles, precision/recall at top 0.1%, 1%, and 5% alert budgets, and three ordered slices of the final holdout that keep equal timestamps together. Budget ties use expected fractional selection to avoid arbitrary row-order effects. These diagnostics are descriptive and do not alter the validation-selected operating threshold.

The post-hoc report was generated from the saved checkpoints without fitting. It reproduced the headline metrics above. Brier scores were **0.2110** (SGD) and **0.1634** (MLP). Average Precision across the three ordered holdout slices was **0.1626 / 0.1557 / 0.1854** (SGD) and **0.3402 / 0.1460 / 0.2341** (MLP), showing slice variability rather than a uniform trend. At a top-5% alert budget, precision/recall were **0.2492 / 0.3560** (SGD) and **0.2911 / 0.4159** (MLP). Lower budgets contain many tied scores for the SGD model; those estimates use fractional expected selection. See the full JSON for calibration deciles and all slice metrics.

## Existing sampled experiment results

The completed baseline and MLP runs used the same 117,725-row deterministic sample and chronological partitions (train **82,468**, validation **17,614**, final holdout **17,643**). These original reports are single experiments on sampled labelled training data, not official competition-test results:

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | Validation threshold |
|---|---:|---:|---:|---:|---:|---:|
| Class-weighted SGD logistic | 0.1637 | 0.8146 | 0.2148 | 0.4563 | 0.2921 | 0.99771 |
| Numeric CPU MLP | 0.1886 | 0.8409 | 0.3120 | 0.3948 | 0.3486 | 0.91641 |

The MLP is not claimed superior from this single sampled comparison. The original metrics are in each model's evaluation JSON. Post-hoc metrics appear in `artifacts/analysis/posthoc_evaluation.json` and must be interpreted as additions, not as metrics present in the earlier reports.

The unseen-entity diagnostic uses exact `card1` values absent from the chronological training period. In this sample, **745 of 17,643** holdout rows had unseen values (591 distinct); 16,898 rows had seen values. `card1` is only an entity proxy, not a verified customer/account identifier, and unseen values are a small subgroup in this sample. Do not generalize that result to customer cold-start performance.

## Results and limitations

The completed full-data GNN run used **590,540 / 590,540** eligible labelled rows across its chronological experiment: **414,446 train**, **88,013 validation**, and **88,081 final holdout**. The training command was run once after lowering only its memory settings to one epoch, batch 64, fanout 2, and hidden width 16. Runtime was **91.6 s**, peak process RSS **1.23 GiB**, minimum available system RAM **1.52 GiB**, and GPU use was **none** (CPU-only PyTorch).

| Full-row temporal GraphSAGE holdout metric | Result |
|---|---:|
| Average Precision | 0.1713 |
| ROC-AUC | 0.8299 |
| Precision | 0.2622 |
| Recall | 0.4016 |
| F1 | 0.3173 |
| Validation-selected threshold | 0.84373 |
| Confusion matrix (TN, FP, FN, TP) | 81,553; 3,463; 1,834; 1,231 |

The GNN metrics above are from the full labelled training file's final chronological holdout. The table above contains the original SGD/MLP metrics from their 117,725-row sampled holdout. Those original report values and the GNN values use different holdout rows and should not be compared directly. The saved GNN report contains split ranges, counts, class weighting, edge metadata, and additional alert/calibration metrics.

### Saved-model comparison on a common holdout

`artifacts/analysis/common_holdout_comparison.json` contains post-hoc predictions from all three saved checkpoints on the same **88,081-row** final chronological holdout from the labelled training file (3,065 fraud rows; `TransactionDT` 13,179,648–15,811,131). Its metrics use the same labels and metric implementation for every model. No model was retrained and no threshold was selected on this holdout. Each saved validation-selected threshold was reused; SGD and MLP thresholds came from their sampled validation period, while GraphSAGE's came from its full-data validation period.

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---:|---:|---:|---:|---:|---:|
| SGD | 0.1546 | 0.8012 | 0.2089 | 0.4333 | 0.2819 | 0.99771 |
| MLP | 0.1784 | 0.8303 | 0.3011 | 0.3670 | 0.3308 | 0.91641 |
| GraphSAGE | 0.1713 | 0.8299 | 0.2622 | 0.4016 | 0.3173 | 0.84373 |

This common-holdout view makes the evaluated rows and labels identical, but the training regimes still differ: SGD and MLP used deterministic 1-in-5 samples, while GraphSAGE used all eligible labelled training rows. It is a single saved-checkpoint comparison with model-specific validation thresholds; it does not establish that GNNs are superior. The Streamlit page labels this separately from each model's original evaluation report. Neither report is official competition-test performance.

The identity table has 144,233 rows with unique transaction join IDs; `DeviceInfo` has 118,666 non-missing values but only 1,786 distinct strings, and `DeviceType` has two values. These are generic platform attributes rather than validated account identities, so they were excluded from graph edges. Address and email-domain values are also too coarse to assert transaction-entity identity. The GNN uses only `card1` as a candidate relation; it can still connect unrelated users if that anonymized field is not a stable card key. No identity join or user-level ground truth is available to establish real-world identity semantics.

All model results remain research references, not production performance. The GNN used one CPU epoch and compact settings; no hyperparameter search, repeated seeds, calibration correction, novelty detector, analyst feedback, or production controls were evaluated. Calibration diagnostics describe scores but do not calibrate them. Novelty is not claimed to automatically detect new fraud schemes.

All models are research references, not production systems. There is no calibration correction, identity join, novelty detector, analyst feedback loop, or claim that novelty scores identify new fraud schemes. The post-hoc calibration deciles and Brier score assess probabilities but do not calibrate them. The original SGD fit reached its configured 50-iteration limit; its saved report is preserved and was not retrained during this completion pass.

## React and FastAPI research interface

The React + TypeScript frontend is served by Vite and uses the local FastAPI service for model metadata, saved evaluation reports, and Python inference. It does not train models or run inference in the browser. From the project root, activate the Python environment created above, then use two PowerShell terminals:

Terminal 1 — start the API:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn fraudshift.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Terminal 2 — install and start the frontend:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The API defaults to `http://127.0.0.1:8000`; set `VITE_API_BASE_URL` in the frontend environment if using a different local API URL. Set `FRAUDSHIFT_CORS_ORIGINS` for a non-default frontend origin. The API accepts CSV uploads up to 10 MiB and 10,000 rows; required model columns are shown in Transaction Scoring, and GraphSAGE only scores rows strictly later than its saved graph context. The common-holdout comparison is kept separate from the original model evaluation reports.

The interface reports saved evaluation metrics and local model availability only. It does not provide live payment monitoring, production controls, automated fraud decisions, or measured fraud savings. The Streamlit app below remains available as a fallback.

## Streamlit review app

After saved baseline artifacts exist, launch from the project root:

```powershell
streamlit run app.py
```

The dashboard displays saved chronological-holdout metrics and, when present, post-hoc calibration, alert-budget, and temporal-slice diagnostics. Choose the classical, MLP, or GraphSAGE model, then upload a CSV with its input columns; the scored investigation queue can be downloaded. GraphSAGE scoring uses the saved causal graph context and rejects timestamps at or before its saved training-data horizon. Scores are review signals, not decisions. Do not upload sensitive payment data to an unapproved environment.

## Experiment foundation (Phase 1a)

Original v0.1 results are preserved and registered, not re-run. See `PROJECT_STATUS.md`,
`docs/baseline/BASELINE_REPORT_v0.1.md` and `python -m fraudshift.experiments --help`.
Verify local artifacts against the baseline manifest with
`python -m fraudshift.experiments manifest-verify`.

## Investigation workspace (2026-11-24)

The existing React application now includes **Investigation workspace**: canonical
CSV mapping, stored transaction search/details, entity history, reference-window
PSI/KS monitoring, independent robust anomaly scores, cases and audited analyst
feedback. It runs without importing PyTorch. Original IEEE-CIS models, frozen
experiments and historical reports are preserved. See
[local investigation setup](docs/INVESTIGATION_WORKSPACE.md) and the current
[completion status](PROJECT_COMPLETION_STATUS.md) for verified work and blockers.

Run the independent test suite without attempting the blocked neural DLL:

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -m pytest --without-torch -p no:cacheprovider
```

This excludes neural-only test modules and explicitly deselects runtime-dependent
cases; it is not a full neural regression result. No dependency installation or
security-policy change is needed for the independent features.
