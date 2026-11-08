# Learning guide: FraudShift foundations

This project is being built in stages. This first guide explains the audit and
the design choices that later modeling work will depend on.

## Why audit first?

A model learns patterns in the columns and labels it receives. Before training,
we need to know which columns exist, how much is missing, whether the target is
valid, and whether a feature may reveal a post-transaction outcome. The IEEE-CIS
files also need to be joined carefully by `TransactionID`. An audit catches
structural problems early; it cannot prove a field is available at scoring time.

## Reading `src/fraudshift/audit.py`

`audit_dataset` reads each expected CSV separately so it does not hold all five
large tables in memory at once. For each readable table it records row and
column counts, dtypes, duplicate rows, missing-value counts and rates, and
feature names. For transaction tables it also summarizes `TransactionDT`,
`TransactionID`, and (where present) the `isFraud` label.

For labels, the positive rate is

\[
\text{positive rate} = \frac{\#(y=1)}{\#(y\in\{0,1\})}.
\]

The negative-to-positive ratio makes severe imbalance visible. Neither quantity
is a performance metric. `value_counts` also preserves unexpected label values
so they are not silently converted into negatives.

The leakage name scan is deliberately a review list. A column named like an
outcome is suspicious, but its actual meaning and point-in-time availability
must be checked against the dataset documentation and intended prediction time.
Conversely, innocuous names can still leak information.

## Why chronological splits matter

Randomly mixing earlier and later transactions can let the training set learn
patterns from the future relative to validation. Later stages will sort by
transaction time and define explicit, reproducible time windows. Entity
cold-start evaluation will separately hold out entities. These answer different
questions: future-time generalization and generalization to unseen entities.

## Smoke tests and evidence

`tests/conftest.py` creates tiny made-up tables only to check code behavior:
file discovery, basic counts, missingness, label summaries, time and ID fields,
and leakage warnings. Passing these tests says the audit plumbing works on that
fixture. It says nothing about real-data quality, fraud detection performance,
or whether the dataset contains a new fraud pattern.

## Next concepts

Later lessons will cover imputation and categorical encoding without fitting on
future rows, binary cross entropy, class weighting, multilayer perceptrons,
precision-recall curves, calibration, temporal graphs, alert budgets, and
ablation studies. Each model will be compared with a relevant baseline on the
same split and metrics.

## Stage 2: classical chronological reference

The first classifier is logistic SGD. For a feature vector \(x\), it estimates
fraud probability using a sigmoid of a linear score:

\[
P(y=1\mid x)=\frac{1}{1+e^{-(w^T x+b)}}.
\]

It is intentionally a CPU-friendly reference, not a deep model. Numeric
features receive median imputation and scaling. Low-cardinality numeric and
string features receive missing-value imputation and one-hot encoding. These
transformers are learned from the training period only, so later categories are
handled as unknowns. `class_weight="balanced"` gives the less common class more
influence during fitting; it does not change validation/test label counts.

Rows are sorted by `TransactionDT`, and equal timestamp values stay in one
partition. The first time period fits the model, the next selects the threshold
that maximizes validation F1, and the last period is evaluated once at that
threshold. Average Precision summarizes precision-recall ranking; ROC-AUC
summarizes positive-vs-negative ranking. Precision, recall, and F1 depend on the
selected threshold. Synthetic tests do not estimate real fraud performance.
