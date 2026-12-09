"""Import/CLI and one representative plot; no experiment execution."""
import matplotlib
import pytest

matplotlib.use("Agg")


def test_cli_and_plot(monkeypatch, tmp_path):
    import main
    import visualize
    monkeypatch.setattr("sys.argv", ["main.py", "--num_epochs", "1", "--experiment", "decryption"])
    args = main.parse_args()
    assert args.num_epochs == 1 and args.experiment == "decryption"
    assert args.split_mode == "random"
    assert args.adaptive_lr is False
    monkeypatch.setattr(visualize.plt, "show", lambda: None)
    path = tmp_path / "results.png"
    visualize.plot_decryption_results({"mock": {"addition_accuracy": 1.0, "decryption_accuracy": 0.5}}, str(path))
    assert path.read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("split_mode", ["random", "commutative"])
@pytest.mark.parametrize("adaptive_lr", [False, True])
def test_main_checkpoint_results_and_resume(monkeypatch, tmp_path, split_mode, adaptive_lr):
    import json
    import torch
    import main
    import train

    monkeypatch.setattr(main, "get_device", lambda: torch.device("cpu"))
    for name in ["plot_training_history", "plot_embeddings", "plot_addition_heatmap"]:
        monkeypatch.setattr(main, name, lambda *args, **kwargs: None)
    # Synthetic epochs: best validation is epoch 1, final weights are epoch 2.
    epoch = 0
    def fake_epoch(model, *args):
        nonlocal epoch
        epoch += 1
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(epoch)
        return 1.0, 0.1
    monkeypatch.setattr(train, "train_epoch", fake_epoch)
    validation = iter([(0.4, 0.8), (0.2, 0.7), (0.1, 0.9)])
    monkeypatch.setattr(train, "evaluate", lambda *args: next(validation))
    # Return distinguishable test metrics determined by saved model weights.
    monkeypatch.setattr(main, "evaluate", lambda model, *args: (float(next(model.parameters()).flatten()[0].detach()), 0.5))
    command = ["main.py", "--p", "5", "--A", "1", "--B", "0",
               "--embedding_dim", "2", "--hidden_dim", "2", "--num_layers", "1",
               "--output_dir", str(tmp_path), "--checkpoint_interval", "2",
               "--split_mode", split_mode]
    if adaptive_lr:
        command.append("--adaptive_lr")
    monkeypatch.setattr("sys.argv", command + ["--num_epochs", "2"])
    main.main()
    run_dir, = tmp_path.iterdir()
    assert ("_commutative" in run_dir.name) == (split_mode == "commutative")
    assert run_dir.name.endswith("_adaptive_lr") == adaptive_lr
    periodic_path = run_dir / "checkpoint_epoch_2.pt"
    checkpoint = torch.load(periodic_path, weights_only=True)
    assert checkpoint["model_config"]["split_mode"] == split_mode
    assert checkpoint["model_config"]["adaptive_lr"] == adaptive_lr
    if adaptive_lr:
        assert checkpoint["model_config"]["adaptive_lr_schedule"] == {"factor": 0.1, "delay_epochs": 1000}
    else:
        del checkpoint["model_config"]["adaptive_lr"]
        torch.save(checkpoint, periodic_path)
    if split_mode == "random":
        # A legacy checkpoint must still resume with the default random split.
        del checkpoint["model_config"]["split_mode"]
        torch.save(checkpoint, periodic_path)

    incompatible = "commutative" if split_mode == "random" else "random"
    monkeypatch.setattr("sys.argv", command + ["--num_epochs", "3", "--resume",
                       "--checkpoint", str(periodic_path), "--split_mode", incompatible])
    with pytest.raises(ValueError, match="configuration mismatch: split_mode"):
        main.main()
    results = json.loads((run_dir / "results.json").read_text())
    assert results["final"]["epoch"] == 2 and results["final"]["test_loss"] == 2.0
    assert results["best"]["epoch"] == 1 and results["best"]["test_loss"] == 1.0
    assert results["test_loss"] == 2.0
    history = json.loads((run_dir / "history.json").read_text())
    assert history["val_accuracy"] == [0.8, 0.7]
    assert (run_dir / "checkpoint.pt").exists()
    assert (run_dir / "checkpoint_epoch_2.pt").exists()

    monkeypatch.setattr("sys.argv", command + ["--num_epochs", "3", "--resume",
                                               "--checkpoint", str(run_dir / "checkpoint_epoch_2.pt")])
    main.main()
    assert list(tmp_path.iterdir()) == [run_dir]
    results = json.loads((run_dir / "results.json").read_text())
    assert results["best"]["epoch"] == results["final"]["epoch"] == 3
    assert not (run_dir / "checkpoint_epoch_3.pt").exists()


@pytest.mark.parametrize("experiment", ["addition", "decryption", "discrete_log"])
def test_commutative_split_routing(monkeypatch, experiment):
    import main
    import torch
    monkeypatch.setattr("sys.argv", ["main.py", "--experiment", experiment,
                                   "--split_mode", "commutative"])
    monkeypatch.setattr(main, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(main, "select_generator", lambda curve: (5, 1))
    monkeypatch.setattr(main.EllipticCurve, "point_order", lambda self, P: 19)
    def stop_at_split(dataset, fraction, seed):
        assert dataset.tensors[0].shape == (361, 2)
        raise RuntimeError("Addition split reached")
    monkeypatch.setattr(main, "split_addition_dataset", stop_at_split)
    if experiment == "discrete_log":
        with pytest.raises(ValueError, match="requires an addition dataset"):
            main.main()
    else:
        with pytest.raises(RuntimeError, match="Addition split reached"):
            main.main()


@pytest.mark.parametrize("experiment", ["addition", "decryption"])
def test_loaded_evaluation_preserves_source_files(monkeypatch, tmp_path, experiment):
    import json
    from pathlib import Path
    import torch
    import main
    from data import generate_addition_data_set
    from ecc import EllipticCurve
    from model import MLP
    from train import save_checkpoint

    command = ["main.py", "--experiment", experiment, "--embedding_dim", "2",
               "--hidden_dim", "2", "--num_layers", "1", "--output_dir", str(tmp_path),
               "--num_decryption_samples", "2"]
    monkeypatch.setattr("sys.argv", command)
    config = vars(main.parse_args()).copy()
    config.update(experiment="addition", num_points=19, num_classes=19, seq_length=2, G=None)
    _, forward, reverse = generate_addition_data_set(EllipticCurve(2, 2, 17))
    model = MLP(19, 2, 2, 2, 19, num_hidden_layers=1)
    optimizer = torch.optim.AdamW(model.parameters())
    history = {"train_loss": [1.0], "train_accuracy": [0.2],
               "val_loss": [1.0], "val_accuracy": [0.2]}
    source = tmp_path / "original_addition"
    source.mkdir()
    checkpoint = source / "checkpoint.pt"
    save_checkpoint(model, optimizer, 1, config, forward, reverse, history, str(checkpoint))
    (source / "best_checkpoint.pt").write_bytes(checkpoint.read_bytes())
    for name in ["results.json", "history.json", "training_history.png", "embeddings.png",
                 "addition_heatmap.png", "decryption_results.png", "recovered_message.txt"]:
        (source / name).write_text("original experiment")
    original = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in source.iterdir()}

    monkeypatch.setattr(main, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(main, "select_generator", lambda curve: (5, 1))
    monkeypatch.setattr(main.EllipticCurve, "_sage_order", lambda self, P=None: 19)
    monkeypatch.setattr(main, "train_model", lambda *args, **kwargs: pytest.fail("Evaluation must not train"))
    monkeypatch.setattr(main, "evaluate", lambda *args: (1.0, 0.2))
    monkeypatch.setattr(main, "evaluate_decryption", lambda *args: 0.5)
    monkeypatch.setattr(main, "evaluate_text_decryption", lambda *args: ("recovered", 1.0, True))
    def save_fake_plot(*args, filepath, **kwargs):
        Path(filepath).write_text("new plot")
    for name in ["plot_training_history", "plot_embeddings", "plot_addition_heatmap", "plot_decryption_results"]:
        monkeypatch.setattr(main, name, save_fake_plot)

    monkeypatch.setattr("sys.argv", command + ["--checkpoint", str(checkpoint)])
    main.main()
    first, = [p for p in tmp_path.iterdir() if p != source]
    first_files = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in first.iterdir()}
    main.main()
    second, = [p for p in tmp_path.iterdir() if p not in [source, first]]
    assert second.name == first.name + "_1"
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in source.iterdir()} == original
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in first.iterdir()} == first_files
    for directory in [first, second]:
        results = json.loads((directory / "results.json").read_text())
        assert results["source_checkpoint"] == str(checkpoint.resolve())
        assert results["checkpoint_epoch"] == 1
        assert results["best"]["epoch"] == 1
        assert json.loads((directory / "history.json").read_text()) == history
        if experiment == "decryption":
            assert (directory / "recovered_message.txt").read_text() == "recovered"
