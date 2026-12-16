import numpy as np
import pandas as pd
import torch

from fraudshift.gnn import (GraphSAGE, build_causal_csr, chronological_indices,
                            score_future_rows, train_gnn_from_csv)


def test_causal_graph_excludes_missing_self_same_time_and_future_edges():
    # Original row order is intentionally not chronological; equal-time nodes
    # cannot message one another and each target has a bounded prior context.
    keys = np.array([7, 7, 0, 7, 7], dtype=np.uint64)
    times = np.array([3, 1, 2, 3, 4], dtype=np.int64)
    indptr, indices = build_causal_csr(keys, times, max_neighbors=2)

    for node in range(len(keys)):
        neighbors = indices[indptr[node]:indptr[node + 1]]
        assert node not in neighbors
        assert len(neighbors) <= 2
        assert all(times[neighbor] < times[node] for neighbor in neighbors)
    assert len(indices) == 4
    assert len(indices[indptr[2]:indptr[3]]) == 0  # missing key


def test_chronological_split_keeps_equal_timestamps_together():
    times = np.array([5, 1, 1, 2, 3, 3, 4, 5, 6, 6], dtype=np.int64)
    splits = chronological_indices(times, .6, .2)
    memberships = {}
    for name, ids in splits.items():
        for time in set(times[ids]):
            assert time not in memberships or memberships[time] == name
            memberships[time] = name
    assert set(memberships) == set(times)


def test_graphsage_forward_shape_and_checkpoint_reload(tmp_path):
    model = GraphSAGE(input_size=4, hidden_size=8)
    roots = torch.randn(3, 4)
    root_neighbors = torch.randn(2, 4)
    root_parent = torch.tensor([0, 2])
    second_neighbors = torch.randn(1, 4)
    second_parent = torch.tensor([1])
    scores = model(roots, root_neighbors, root_parent, second_neighbors, second_parent)
    assert scores.shape == (3,)

    checkpoint = tmp_path / "gnn_model.pt"
    torch.save({"state_dict": model.state_dict(), "input_size": 4, "hidden_size": 8}, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = GraphSAGE(saved["input_size"], saved["hidden_size"])
    restored.load_state_dict(saved["state_dict"])
    model.eval()
    restored.eval()
    assert torch.allclose(model(roots, root_neighbors, root_parent, second_neighbors, second_parent),
                          restored(roots, root_neighbors, root_parent, second_neighbors, second_parent))


def test_gnn_full_pipeline_synthetic_smoke(tmp_path):
    frame = pd.DataFrame({
        "TransactionID": np.arange(1, 241),
        "TransactionDT": np.repeat(np.arange(120), 2),
        "isFraud": np.arange(240) % 2,
        "TransactionAmt": np.linspace(1, 100, 240),
        "card1": np.arange(240) % 8,
    })
    path = tmp_path / "train_transaction.csv"
    frame.to_csv(path, index=False)
    result = train_gnn_from_csv(path, tmp_path / "artifacts", {
        "project": {"seed": 13}, "data": {},
        "gnn": {"csv_chunk_size": 40, "max_neighbors": 4, "fanout": 2,
                "batch_size": 32, "hidden_size": 8, "epochs": 1, "num_threads": 1},
    })
    assert result["eligible_labeled_rows"] == 240
    assert result["all_eligible_rows_accounted_for"]
    assert sum(part["rows"] for part in result["splits"].values()) == 240
    assert result["graph"]["labels_in_graph"] is False
    assert result["confusion_matrix"]["tn"] + result["confusion_matrix"]["fp"] + result["confusion_matrix"]["fn"] + result["confusion_matrix"]["tp"] == result["splits"]["test"]["rows"]
    checkpoint = torch.load(tmp_path / "artifacts" / "gnn_model.pt", map_location="cpu", weights_only=True)
    assert checkpoint["input_size"] == len(result["features"]["columns"])


def test_saved_graph_context_scores_only_future_rows(tmp_path):
    directory = tmp_path / "gnn_context"
    directory.mkdir()
    historical = pd.DataFrame({"card1": [11, 12, 11, 11]})
    keys = pd.util.hash_pandas_object(historical["card1"], index=False).to_numpy(dtype=np.uint64)
    times = np.array([1, 2, 3, 4], dtype=np.int64)
    indptr, edges = build_causal_csr(keys, times, 2)
    np.save(directory / "gnn_node_features.npy", np.array([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=np.float32))
    np.save(directory / "gnn_neighbor_indptr.npy", indptr)
    np.save(directory / "gnn_neighbor_indices.npy", edges)
    np.save(directory / "gnn_card1_keys.npy", keys)
    np.save(directory / "gnn_times.npy", times)
    prep = {"feature_columns": ["TransactionDT", "amount"], "medians": [0, 0],
            "means": [0, 0], "scales": [1, 1], "fanout": 2, "max_neighbors": 2}
    model = GraphSAGE(2, 8).eval()
    future = pd.DataFrame({"TransactionDT": [5], "amount": [5.0], "card1": [11]})
    result = score_future_rows(future, model, directory, prep, .5)
    assert len(result) == 1
    assert 0 <= result.iloc[0]["fraud_score"] <= 1

    past = future.assign(TransactionDT=4)
    try:
        score_future_rows(past, model, directory, prep, .5)
    except ValueError as error:
        assert "strictly after" in str(error)
        assert "incoming minimum 4" in str(error) and "saved context maximum 4" in str(error)
    else:
        raise AssertionError("Past/tied timestamps must be rejected for app inference.")
