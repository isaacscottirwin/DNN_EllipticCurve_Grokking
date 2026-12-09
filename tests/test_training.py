import math

import pytest
import torch
from model import MLP, Transformer
from torch.utils.data import DataLoader, TensorDataset
from train import evaluate, load_checkpoint, save_checkpoint, train_model


@pytest.mark.parametrize("architecture", ["mlp", "transformer"])
def test_forward_shape(architecture):
    if architecture == "mlp":
        model = MLP(19, 2, 4, 8, 19, num_hidden_layers=1)
    else:
        model = Transformer(19, 4, 8, 19, num_heads=2, num_layers=1)
    assert model(torch.tensor([[0, 1], [2, 3], [18, 0]])).shape == (3, 19)


def test_one_epoch_and_checkpoint(tmp_path):
    torch.manual_seed(4)
    model = MLP(3, 2, 4, 8, 3, num_hidden_layers=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.tensor([[0, 0], [0, 1], [1, 1], [2, 0]]),
                                    torch.tensor([0, 1, 2, 2])), batch_size=2)
    cpu = torch.device("cpu")
    before = model.embedding.weight.detach().clone()
    history = train_model(model, loader, loader, optimizer, 1, cpu)
    assert all(len(values) == 1 and math.isfinite(values[0]) for values in history.values())
    assert not torch.equal(before, model.embedding.weight)
    loss, accuracy = evaluate(model, loader, torch.nn.CrossEntropyLoss(), cpu)
    assert math.isfinite(loss) and 0 <= accuracy <= 1

    checkpoint = tmp_path / "tiny.pt"
    mapping = {None: 0, (5, 1): 1}
    reverse = {0: None, 1: (5, 1)}
    save_checkpoint(model, optimizer, 1, {"name": "tiny"}, mapping, reverse, history, str(checkpoint))
    restored = MLP(3, 2, 4, 8, 3, num_hidden_layers=1)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.5)
    result = load_checkpoint(restored, restored_optimizer, str(checkpoint), cpu)
    assert result[2:] == (1, {"name": "tiny"}, mapping, reverse, history)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b)
    assert restored_optimizer.param_groups[0]["lr"] == 0.01
    for old, new in zip(optimizer.state.values(), restored_optimizer.state.values()):
        for key in old:
            torch.testing.assert_close(old[key], new[key])
    assert evaluate(restored, loader, torch.nn.CrossEntropyLoss(), cpu) == (loss, accuracy)


def test_best_periodic_and_resume(tmp_path, monkeypatch):
    import train
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    metrics = iter([(0.9, 0.5), (0.8, 0.8), (0.4, 0.8), (0.1, 0.7)])
    monkeypatch.setattr(train, "train_epoch", lambda *args: (1.0, 0.0))
    monkeypatch.setattr(train, "evaluate", lambda *args: next(metrics))
    options = dict(run_dir=tmp_path, model_config={"name": "tiny"},
                   point_to_id={None: 0}, id_to_point={0: None}, checkpoint_interval=2)
    history = train.train_model(model, None, None, optimizer, 4, torch.device("cpu"), **options)
    best_path = tmp_path / "best_checkpoint.pt"
    best = torch.load(best_path, weights_only=True)
    assert best["epoch"] == 3  # equal accuracy, lower loss
    assert train.best_validation(best["history"]) == (0.8, 0.4, 3)
    assert sorted(p.name for p in tmp_path.glob("checkpoint_epoch_*.pt")) == [
        "checkpoint_epoch_2.pt", "checkpoint_epoch_4.pt"]
    assert len(history["val_loss"]) == 4

    # Resume from before the best model: a tie with higher loss cannot replace it.
    loaded = train.load_checkpoint(model, optimizer, str(tmp_path / "checkpoint_epoch_2.pt"), torch.device("cpu"))
    assert loaded[2:6] == (2, options["model_config"], options["point_to_id"], options["id_to_point"])
    original = best_path.read_bytes()
    metrics = iter([(0.6, 0.8), (0.4, 0.8), (0.05, 0.7)])
    resumed = train.train_model(model, None, None, optimizer, 5, torch.device("cpu"),
                               start_epoch=loaded[2], history=loaded[-1], **options)
    assert best_path.read_bytes() == original
    assert not (tmp_path / "checkpoint_epoch_5.pt").exists()

    # Absolute epoch 6 triggers periodic saving; higher accuracy wins even with higher loss.
    metrics = iter([(0.9, 0.9)])
    train.train_model(model, None, None, optimizer, 6, torch.device("cpu"),
                      start_epoch=5, history=resumed, **options)
    best = torch.load(best_path, weights_only=True)
    assert best["epoch"] == 6
    assert (tmp_path / "checkpoint_epoch_6.pt").exists()
    assert train.load_checkpoint(model, optimizer, str(best_path), torch.device("cpu"))[-1] == resumed


def test_legacy_history_preserves_best_and_periodic_can_be_disabled(tmp_path, monkeypatch):
    import train
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    history = {"train_loss": [1.0, 1.0], "train_accuracy": [0.1, 0.1],
               "val_loss": [0.2, 0.8], "val_accuracy": [0.9, 0.5]}
    monkeypatch.setattr(train, "train_epoch", lambda *args: (1.0, 0.1))
    monkeypatch.setattr(train, "evaluate", lambda *args: (0.3, 0.8))
    train.train_model(model, None, None, optimizer, 3, torch.device("cpu"),
                      start_epoch=2, history=history, run_dir=tmp_path, checkpoint_interval=0)
    assert train.best_validation(history) == (0.9, 0.2, 1)
    assert list(tmp_path.iterdir()) == []  # Cannot recreate missing epoch-1 weights.


def test_adaptive_lr_timing_and_resume(tmp_path, monkeypatch, capsys):
    import train
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW([
        {"params": [model.weight], "lr": 0.01},
        {"params": [model.bias], "lr": 0.02}])
    monkeypatch.setattr(train, "train_epoch", lambda *args: (1.0, 0.5))
    metrics = iter([(1.0, 0.9), (0.5, 1.0)])
    monkeypatch.setattr(train, "evaluate", lambda *args: next(metrics))
    options = dict(adaptive_lr=True, run_dir=tmp_path, checkpoint_interval=2,
                   model_config={"adaptive_lr": True}, point_to_id={}, id_to_point={})
    history = train_model(model, None, None, optimizer, 2, torch.device("cpu"), **options)
    assert history["learning_rate"] == [0.01, 0.01]
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.001, 0.002])
    loaded = load_checkpoint(model, optimizer, str(tmp_path / "checkpoint_epoch_2.pt"), torch.device("cpu"))
    monkeypatch.setattr(train, "evaluate", lambda *args: (0.5, 1.0))
    history = train_model(model, None, None, optimizer, 1002, torch.device("cpu"),
                          start_epoch=loaded[2], history=loaded[-1], adaptive_lr=True,
                          log_interval=2000)
    assert history["learning_rate"][2:] == pytest.approx([0.001] * 1000)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.0001, 0.0002])
    save_checkpoint(model, optimizer, 1002, {"adaptive_lr": True}, {}, {}, history,
                    str(tmp_path / "second.pt"))
    loaded = load_checkpoint(model, optimizer, str(tmp_path / "second.pt"), torch.device("cpu"))
    history = train_model(model, None, None, optimizer, 1004, torch.device("cpu"),
                          start_epoch=loaded[2], history=loaded[-1], adaptive_lr=True)
    assert history["learning_rate"][-2:] == pytest.approx([0.0001, 0.0001])
    assert len(history["learning_rate"]) == len(history["val_accuracy"]) == 1004
    assert capsys.readouterr().out.count("learning rate reduced") == 2


def test_adaptive_lr_disabled(monkeypatch):
    import train
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    monkeypatch.setattr(train, "train_epoch", lambda *args: (1.0, 1.0))
    monkeypatch.setattr(train, "evaluate", lambda *args: (1.0, 1.0))
    history = train_model(model, None, None, optimizer, 2, torch.device("cpu"))
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert "learning_rate" not in history
