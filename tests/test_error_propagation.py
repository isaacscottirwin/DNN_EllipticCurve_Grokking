from pathlib import Path

import torch

from error_propagation import select_checkpoints, reconstruct_model
from model import MLP, Transformer


def test_selection_spans_types_and_accuracies():
    candidates = [{"path": Path(f"{model}/{kind}/{i}.pt"), "model": model,
                   "kind": kind, "score": i / 9}
                  for model in ["mlp", "transformer"]
                  for kind in ["best", "final", "periodic"] for i in range(10)]
    selected = select_checkpoints(candidates, 25)
    assert len(selected) == len({item["path"] for item in selected}) == 25
    for model in ["mlp", "transformer"]:
        for kind in ["best", "final", "periodic"]:
            scores = [item["score"] for item in selected if (item["model"], item["kind"]) == (model, kind)]
            assert min(scores) == 0 and max(scores) == 1
    assert select_checkpoints(candidates, 25) == selected
    assert len(select_checkpoints(candidates[:2], 25)) == 2
    assert select_checkpoints([], 25) == []


def test_reconstruction_and_output_isolation(tmp_path, monkeypatch, crypto):
    import csv
    import json
    import error_propagation as experiment
    from data import create_point_mapping

    forward, reverse = create_point_mapping(crypto.curve)
    config = dict(experiment="addition", p=17, A=2, B=2, num_points=19, seq_length=2,
                  embedding_dim=4, hidden_dim=8, num_classes=19, num_layers=1,
                  num_heads=2, dropout=0.0, train_fraction=0.4, weight_decay=1.0)
    for name, model in [("mlp", MLP(19, 2, 4, 8, 19, num_hidden_layers=1)),
                        ("transformer", Transformer(19, 4, 8, 19, num_heads=2, num_layers=1))]:
        directory = tmp_path / name
        directory.mkdir()
        checkpoint = {"model_config": dict(config, model=name), "model_state_dict": model.state_dict(),
                      "point_to_id": forward, "id_to_point": reverse, "epoch": 1,
                      "history": {"train_accuracy": [0.6], "val_accuracy": [0.5]}}
        torch.save(checkpoint, directory / "checkpoint.pt")
        restored = reconstruct_model(checkpoint)
        assert not restored.training
        for key, value in restored.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[key])
    original = {p: p.read_bytes() for p in tmp_path.rglob("*.pt")}
    monkeypatch.setattr(experiment, "EllipticCurveElGamal", lambda *args: crypto)
    monkeypatch.setattr(experiment, "neural_addition", lambda *args: None)
    datasets = []
    def fake_decryption(model, curve, loader, *args):
        assert len(loader.dataset) == 1000
        datasets.append(loader.dataset)
        return 0.25
    monkeypatch.setattr(experiment, "evaluate_decryption", fake_decryption)
    monkeypatch.setattr("sys.argv", ["error_propagation.py", "--runs_dir", str(tmp_path)])
    experiment.main()
    first = tmp_path / "error_propagation" / "run_1"
    saved = {p.name: p.read_bytes() for p in first.iterdir()}
    experiment.main()
    assert (tmp_path / "error_propagation" / "run_2" / "results.csv").exists()
    assert {p.name: p.read_bytes() for p in first.iterdir()} == saved
    assert all(p.read_bytes() == contents for p, contents in original.items())
    assert datasets[0] is datasets[1] and datasets[2] is datasets[3]
    for before, after in zip(datasets[0].tensors, datasets[2].tensors):
        assert torch.equal(before, after)
    with (first / "results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert all(float(row["addition_accuracy"]) == 19 / 361 for row in rows)
    assert all(row["split_mode"] == "random" for row in rows)
    assert json.loads((first / "experiment.json").read_text())["seed"] == 42
    assert (first / "error_propagation.png").read_bytes().startswith(b"\x89PNG")
