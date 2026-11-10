"""Bounded synthetic experiments; never access raw CSVs or saved model directories."""
from dataclasses import replace
import json

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from fraudshift.experiments.fair_runner import (
    MODELS, FairConfig, aligned_predictions, causal_graph, evaluation_metrics,
    predict_model, run_comparison, synthetic_transactions, transform,
)
from fraudshift.experiments.registry import ExperimentRegistry
from fraudshift.experiments.splits import chronological_assignment
from fraudshift.gnn import GraphSAGE
from fraudshift.mlp import FraudMLP


@pytest.fixture(scope="module")
def experiments(tmp_path_factory):
    root = tmp_path_factory.mktemp("fair-synthetic")
    frame = synthetic_transactions(240)
    frame["post_outcome"] = frame.isFraud  # explicit input schema must ignore this.
    config = FairConfig(seeds=(13,), epochs=1, hidden_size=8, batch_size=32)
    first = run_comparison(frame, root, config, "synthetic-original")
    changed = frame.copy()
    assignment, _, _ = chronological_assignment(frame.TransactionDT.to_numpy())
    changed.loc[assignment != 0, "isFraud"] = 1 - changed.loc[assignment != 0, "isFraud"]
    second = run_comparison(changed.sample(frac=1, random_state=9), root, config,
                            "synthetic-label-mutation")
    third = run_comparison(frame.sample(frac=1, random_state=4), root, config,
                           "synthetic-repeat")
    return root, frame, config, first, second, third


def group(root, summary):
    return root / "experiments/comparisons" / summary["comparison_id"]


def record(root, summary, name):
    run = next(r for r in summary["runs"] if r["model"] == name)
    return root / "experiments/runs" / run["run_id"]


def test_shared_training_ids_and_saved_prediction_alignment(experiments):
    root, _, _, first, *_ = experiments
    directory = group(root, first)
    membership = pd.read_csv(directory / "transaction_ids.csv")
    expected_train = membership.loc[membership.used_for_training, "TransactionID"]
    registry = ExperimentRegistry(root / "experiments/runs")
    hashes = []
    for run in first["runs"]:
        rec = registry.get(run["run_id"])
        hashes.append(rec["split"]["id_sha256"])
        saved = pd.read_csv(record(root, first, run["model"]) / "predictions.csv")
        assert set(saved.loc[saved.split == "train", "TransactionID"]) == set(expected_train)
        for split in ["validation", "holdout"]:
            assert set(saved.loc[saved.split == split, "TransactionID"]) == set(
                membership.loc[membership.split == split, "TransactionID"])
        scores = aligned_predictions(saved.TransactionID, saved.sample(frac=1, random_state=8))
        np.testing.assert_allclose(scores, saved.fraud_score)
        assert json.loads((record(root, first, run["model"]) / "alignment.json").read_text())["verified"]
        assert rec["comparable_under_fair_protocol"]
        assert rec["config"]["source"]["commit"]
        assert rec["config"]["source"]["source_sha256"]
        assert rec["resources"]["training_vram_mb"] == 0
    assert all(h == hashes[0] for h in hashes)


def test_evaluation_label_mutation_cannot_change_training_or_predictions(experiments):
    root, _, _, first, second, _ = experiments
    for filename in ["preprocessing.json", "split.json"]:
        assert (group(root, first) / filename).read_bytes() == (group(root, second) / filename).read_bytes()
    for key in ["transaction_ids", "times", "indptr", "neighbors"]:
        a = np.load(group(root, first) / "graph.npz")[key]
        b = np.load(group(root, second) / "graph.npz")[key]
        np.testing.assert_array_equal(a, b)
    for name in MODELS:
        a, b = record(root, first, name), record(root, second, name)
        assert (a / "predictions.csv").read_bytes() == (b / "predictions.csv").read_bytes()
        if name == "sgd":
            aa, bb = joblib.load(a / "model.joblib"), joblib.load(b / "model.joblib")
            np.testing.assert_array_equal(aa.coef_, bb.coef_)
            np.testing.assert_array_equal(aa.intercept_, bb.intercept_)
        else:
            aa = torch.load(a / "model.pt", weights_only=True)["state_dict"]
            bb = torch.load(b / "model.pt", weights_only=True)["state_dict"]
            assert all(torch.equal(aa[k], bb[k]) for k in aa)
        rec = json.loads((b / "run.json").read_text())
        assert rec["threshold"] == {"value": .5, "selection": "fixed before data; no label tuning"}


def test_repeat_and_shuffled_input_are_reproducible(experiments):
    root, _, _, first, _, third = experiments
    for name in MODELS:
        assert ((record(root, first, name) / "predictions.csv").read_bytes() ==
                (record(root, third, name) / "predictions.csv").read_bytes())


def test_graph_edges_causal_and_no_neighbor_control(experiments):
    root, _, _, first, *_ = experiments
    data = np.load(group(root, first) / "graph.npz")
    assert len(data["neighbors"]) > 0
    for node in range(len(data["times"])):
        neighbors = data["neighbors"][data["indptr"][node]:data["indptr"][node + 1]]
        assert node not in neighbors
        assert (data["times"][neighbors] < data["times"][node]).all()
    control = json.loads((record(root, first, "graphsage_no_neighbors") / "run.json").read_text())
    graph = json.loads((record(root, first, "graphsage") / "run.json").read_text())
    assert control["config"]["graph_edges"] == 0 < graph["config"]["graph_edges"]
    a = torch.load(record(root, first, "graphsage") / "model.pt", weights_only=True)
    b = torch.load(record(root, first, "graphsage_no_neighbors") / "model.pt", weights_only=True)
    assert a["state_dict"].keys() == b["state_dict"].keys()


def test_checkpoints_reload_with_saved_preprocessing(experiments):
    root, _, config, first, *_ = experiments
    directory = group(root, first)
    frame = pd.read_csv(directory / "synthetic_input.csv")
    graph = np.load(directory / "graph.npz")
    selected = frame.set_index("TransactionID").loc[graph["transaction_ids"]].reset_index()
    x = transform(selected, json.loads((directory / "preprocessing.json").read_text()))
    for name in MODELS:
        run = record(root, first, name)
        if name == "sgd":
            model = joblib.load(run / "model.joblib")
        else:
            saved = torch.load(run / "model.pt", weights_only=True)
            model = (FraudMLP(saved["input_size"], saved["hidden_size"]) if name == "mlp"
                     else GraphSAGE(saved["input_size"], saved["hidden_size"], .15))
            model.load_state_dict(saved["state_dict"])
        edges = (graph["indptr"], graph["neighbors"])
        if name == "graphsage_no_neighbors":
            edges = (np.zeros(len(x) + 1, dtype=np.uint64), np.empty(0, dtype=np.uint32))
        scores = predict_model(name, model, x, edges, config)
        persisted = pd.read_csv(run / "predictions.csv")
        np.testing.assert_allclose(scores, aligned_predictions(selected.TransactionID, persisted), atol=1e-6)


@pytest.mark.parametrize("case", ["duplicate", "missing", "extra", "fractional", "nan_score"])
def test_prediction_misalignment_is_rejected(case):
    frame = pd.DataFrame({"TransactionID": [1, 2], "fraud_score": [.2, .8]})
    if case == "duplicate": frame.loc[1, "TransactionID"] = 1
    if case == "missing": frame = frame.iloc[:1]
    if case == "extra": frame.loc[1, "TransactionID"] = 3
    if case == "fractional": frame["TransactionID"] = [1., 2.5]
    if case == "nan_score": frame.loc[1, "fraud_score"] = np.nan
    with pytest.raises(ValueError):
        aligned_predictions([1, 2], frame)


def test_future_features_cannot_influence_preprocessing_or_training_predictions(tmp_path):
    frame = synthetic_transactions(120)
    config = FairConfig(seeds=(7,), epochs=1, hidden_size=4)
    a = run_comparison(frame, tmp_path, config, "future-base")
    changed = frame.copy()
    assignment, _, _ = chronological_assignment(frame.TransactionDT.to_numpy())
    changed.loc[assignment != 0, ["signal", "TransactionAmt"]] = 1e6
    b = run_comparison(changed, tmp_path, config, "future-mutated")
    assert ((group(tmp_path, a) / "preprocessing.json").read_bytes() ==
            (group(tmp_path, b) / "preprocessing.json").read_bytes())
    for name in MODELS:
        aa = pd.read_csv(record(tmp_path, a, name) / "predictions.csv")
        bb = pd.read_csv(record(tmp_path, b, name) / "predictions.csv")
        np.testing.assert_array_equal(aa.loc[aa.split == "train", "fraud_score"],
                                      bb.loc[bb.split == "train", "fraud_score"])


def test_safe_outputs_and_input_validation(tmp_path, experiments):
    root, frame, config, first, *_ = experiments
    with pytest.raises(FileExistsError):
        run_comparison(frame, root, config, first["comparison_id"])
    with pytest.raises(ValueError):
        run_comparison(frame, tmp_path, config, "../escape")
    unmarked = frame.copy(); unmarked.attrs.clear()
    with pytest.raises(ValueError, match="synthetic"):
        run_comparison(unmarked, tmp_path, config)
    duplicate = frame.copy(); duplicate.loc[1, "TransactionID"] = duplicate.loc[0, "TransactionID"]
    with pytest.raises(ValueError, match="TransactionID"):
        run_comparison(duplicate, tmp_path, config)
    with pytest.raises(ValueError): replace(config, epochs=0).validate()
    with pytest.raises(ValueError): synthetic_transactions(5001)
    with pytest.raises(ValueError, match="metadata"):
        causal_graph(frame, 2)
    assert not (tmp_path / "artifacts").exists()


def test_missing_keys_and_timestamp_ties_make_no_edges():
    frame = pd.DataFrame({"TransactionID": [5, 2, 9, 1], "TransactionDT": [2, 1, 1, 3],
                          "card1": [8., 8., 8., np.nan]})
    indptr, edges = causal_graph(frame, 2)
    assert set(edges[indptr[0]:indptr[1]]) == {1, 2}
    assert indptr[1] == indptr[2] == indptr[3] == indptr[4]


def test_single_class_evaluation_does_not_select_models():
    result = evaluation_metrics(np.zeros(3), np.array([.1, .7, .4]), .5)
    assert result["roc_auc"] is None and result["single_class"]
    assert result["alert_count"] == 1


def test_no_neighbor_control_is_invariant_to_key_changes(tmp_path):
    config = FairConfig(seeds=(5,), epochs=1, hidden_size=4)
    frame = synthetic_transactions(120)
    original = run_comparison(frame, tmp_path, config, "control-key-base")
    frame["card1"] = np.nan
    altered = run_comparison(frame, tmp_path, config, "control-key-empty")
    for name in ["sgd", "mlp", "graphsage_no_neighbors"]:
        assert ((record(tmp_path, original, name) / "predictions.csv").read_bytes() ==
                (record(tmp_path, altered, name) / "predictions.csv").read_bytes())


def test_all_missing_constant_features_and_no_transaction_dt(tmp_path):
    frame = synthetic_transactions(120)
    frame["TransactionAmt"] = np.nan
    frame["signal"] = 3.
    result = run_comparison(frame, tmp_path,
                            FairConfig(seeds=(3,), epochs=1, hidden_size=4,
                                       include_transaction_dt=False), "constant-missing")
    prep = json.loads((group(tmp_path, result) / "preprocessing.json").read_text())
    assert prep["columns"] == ["TransactionAmt", "signal"]
    assert prep["medians"] == [0., 3.] and prep["scales"] == [1., 1.]
    assert all(np.isfinite(pd.read_csv(record(tmp_path, result, name) / "predictions.csv")
                           .fraud_score).all() for name in MODELS)
