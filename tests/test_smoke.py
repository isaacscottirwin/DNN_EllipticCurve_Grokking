"""Import/CLI and one representative plot; no experiment execution."""
import matplotlib

matplotlib.use("Agg")


def test_cli_and_plot(monkeypatch, tmp_path):
    import main
    import visualize
    monkeypatch.setattr("sys.argv", ["main.py", "--num_epochs", "1", "--experiment", "decryption"])
    args = main.parse_args()
    assert args.num_epochs == 1 and args.experiment == "decryption"
    monkeypatch.setattr(visualize.plt, "show", lambda: None)
    path = tmp_path / "results.png"
    visualize.plot_decryption_results({"mock": {"addition_accuracy": 1.0, "decryption_accuracy": 0.5}}, str(path))
    assert path.read_bytes().startswith(b"\x89PNG")
