"""Analyze saved p=17 addition embeddings without training any models.

Frequency labels depend on the chosen generator. Fourier-filtered circles are
constructed approximations, not independent evidence of learned group structure.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from data import enumerate_points
from ecc import EllipticCurve
from error_propagation import reconstruct_model
from model import MLP, Transformer


def cyclic_order(curve, point_to_id, id_to_point):
    """Find a generator by enumeration; verify the entire small cyclic group."""
    points = enumerate_points(curve)
    n = len(points)
    if set(point_to_id) != set(points) or set(point_to_id.values()) != set(range(n)):
        raise ValueError("Checkpoint mapping does not cover the curve exactly once")
    if any(id_to_point.get(i) != point for point, i in point_to_id.items()):
        raise ValueError("Checkpoint point mappings are not inverses")
    for generator in points:
        if generator is None:
            continue
        multiples = [curve.scalar_multiplication(k, generator) for k in range(n)]
        if len(set(multiples)) == n and curve.scalar_multiplication(n, generator) is None:
            return generator, [point_to_id[point] for point in multiples]
    raise ValueError("The full curve group is not cyclic")


def angular_consistency(projection, tolerance=1e-8):
    """Rotation-independent comparison; all nonzero characters include reflections.

    If any radius is near zero, angles are undefined: report null measurements
    instead of silently dropping pairs or inventing angles for those points.
    """
    z = projection[:, 0] + 1j * projection[:, 1]
    radii = np.abs(z)
    threshold = tolerance * radii.max()
    invalid = radii <= threshold
    result = {"angular_reliable": not bool(invalid.any()),
              "near_zero_radii": int(invalid.sum()),
              "minimum_relative_radius": float(radii.min() / radii.max()) if radii.max() else 0.0,
              "group_mean_error": None, "group_rms_error": None,
              "group_max_error": None, "best_character": None, "character_fit_error": None}
    if invalid.any():
        return result
    u = z / radii
    v = u * u[0].conjugate()
    n = len(v)
    indices = np.arange(n)
    errors = np.abs(v[(indices[:, None] + indices) % n] - v[:, None] * v)
    characters = np.exp(2j * np.pi * np.arange(1, n)[:, None] * indices / n)
    fits = np.sqrt(np.mean(np.abs(characters - v) ** 2, axis=1))
    best = int(np.argmin(fits))
    result.update(group_mean_error=float(errors.mean()),
                  group_rms_error=float(np.sqrt(np.mean(errors**2))),
                  group_max_error=float(errors.max()), best_character=best + 1,
                  character_fit_error=float(fits[best]))
    return result


def analyze_embeddings(weights):
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 2 or min(weights.shape) < 3 or not np.isfinite(weights).all():
        raise ValueError("Expected a finite embedding matrix with at least three rows and columns")
    n = len(weights)
    if n % 2 == 0:
        raise ValueError("This frequency-pair analysis requires an odd group order")
    centered = weights - weights.mean(axis=0)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    projection = u[:, :3] * singular[:3]
    energy = float(np.sum(centered**2))
    variance = singular**2 / energy if energy else np.zeros_like(singular)
    coefficients = np.fft.fft(centered, axis=0, norm="ortho")
    spectrum = np.sum(np.abs(coefficients)**2, axis=1)
    spectrum = spectrum / spectrum.sum() if energy else np.zeros(n)
    frequencies = np.arange(1, (n + 1) // 2)
    paired = spectrum[frequencies] + spectrum[-frequencies]
    ranking = np.argsort(-paired, kind="stable")
    reconstructions, errors = [], []
    for count in range(1, min(3, len(frequencies)) + 1):
        retained = frequencies[ranking[:count]]
        filtered = np.zeros_like(coefficients)
        filtered[retained] = coefficients[retained]
        filtered[-retained] = coefficients[-retained]
        reconstruction = np.fft.ifft(filtered, axis=0, norm="ortho").real
        reconstructions.append(reconstruction)
        errors.append(float(np.linalg.norm(centered - reconstruction) / np.sqrt(energy)) if energy else 0.0)
    metrics = {"zero_energy": energy == 0,
               "dominant_frequency": int(frequencies[ranking[0]]) if energy else None,
               "top1_energy": float(paired[ranking[:1]].sum()),
               "top2_energy": float(paired[ranking[:2]].sum()),
               "top3_energy": float(paired[ranking[:3]].sum()),
               "svd_explained_variance": variance.tolist(),
               "svd_cumulative_variance": np.cumsum(variance).tolist(),
               "reconstruction_errors": errors,
               **angular_consistency(projection)}
    return metrics, {"centered": centered, "projection": projection,
                     "singular_values": singular, "fourier_coefficients": coefficients,
                     "fourier_spectrum": spectrum, "paired_spectrum": paired,
                     "fourier_cumulative": np.cumsum(paired[ranking]),
                     "ranked_frequencies": frequencies[ranking],
                     "reconstructions": np.array(reconstructions)}


def find_runs(runs_dir):
    """Read one saved checkpoint per run, not every periodic model."""
    runs = []
    for directory in sorted(runs_dir.iterdir()):
        if not directory.is_dir():
            continue
        paths = sorted(directory.glob("checkpoint_epoch_*.pt"))
        paths += [p for p in [directory / "best_checkpoint.pt", directory / "checkpoint.pt"] if p.exists()]
        if not paths:
            continue
        anchor = directory / "checkpoint.pt"
        if not anchor.exists():
            anchor = paths[-1]
        checkpoint = torch.load(anchor, map_location="cpu", weights_only=True)
        config = checkpoint["model_config"]
        if (config.get("experiment"), config.get("p"), config.get("A"), config.get("B")) != ("addition", 17, 2, 2):
            continue
        if config.get("model") not in ("mlp", "transformer"):
            continue
        history = checkpoint["history"]
        # A run's history can extend past its best checkpoint.
        history_path = directory / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text())
        candidates = []
        for path in paths:
            if path.stem.startswith("checkpoint_epoch_"):
                epoch = int(path.stem.removeprefix("checkpoint_epoch_"))
            elif path == anchor:
                epoch = checkpoint["epoch"]
            else:
                epoch = torch.load(path, map_location="cpu", weights_only=True)["epoch"]
            if 0 < epoch <= min(len(history["train_accuracy"]), len(history["val_accuracy"])):
                candidates.append({"path": path, "epoch": epoch,
                                   "train": history["train_accuracy"][epoch - 1],
                                   "val": history["val_accuracy"][epoch - 1]})
        if candidates:
            runs.append({"directory": directory, "config": config,
                         "history": history, "candidates": candidates})
    return runs


def select_checkpoints(runs, count):
    transformers = [run for run in runs if run["config"]["model"] == "transformer"]
    if not transformers:
        raise ValueError("No p=17 addition Transformer checkpoints found")
    primary = max(transformers, key=lambda r: (
        r["config"].get("adaptive_lr", False) and r["config"].get("split_mode") == "commutative",
        r["history"]["val_accuracy"][-1], len(r["candidates"])))
    candidates = sorted(primary["candidates"], key=lambda c: c["epoch"])
    # Keep one snapshot per epoch, preferring final/best over periodic duplicates.
    candidates = list({c["epoch"]: c for c in candidates}.values())
    selected = []
    mlps = [c for r in runs if r["config"]["model"] == "mlp" for c in r["candidates"]]
    if mlps:
        selected.append(max(mlps, key=lambda c: (c["train"] - c["val"], c["epoch"])))
    other = [c for r in transformers if r is not primary for c in r["candidates"]]
    if other:
        selected.append(max(other, key=lambda c: (c["val"], c["epoch"])))
    budget = count - len(selected)
    chosen = []
    # Observed accuracy targets cover the transition; epochs alone do not label stages.
    for target in [0.0, 0.5, 0.9, 1.0]:
        candidate = min(candidates, key=lambda c: (abs(c["val"] - target), c["epoch"]))
        if candidate not in chosen:
            chosen.append(candidate)
    if candidates[-1] not in chosen:
        chosen.append(candidates[-1])
    while len(chosen) < min(budget, len(candidates)):
        # Fill remaining slots using farthest epochs for an even timeline.
        remaining = [c for c in candidates if c not in chosen]
        chosen.append(max(remaining, key=lambda c: min(abs(c["epoch"] - x["epoch"]) for x in chosen)))
    selected += chosen[:budget]
    return primary, sorted(selected, key=lambda c: (str(c["path"].parent), c["epoch"]))


def draw_projection(ax, projection, title, three_dimensional=False):
    n = len(projection)
    closed = np.vstack([projection, projection[0]])
    if three_dimensional:
        ax.plot(*closed[:, :3].T, color="0.65", linewidth=0.8)
        ax.scatter(*projection[:, :3].T, c=np.arange(n), cmap="twilight", vmin=0, vmax=n)
        for k, xyz in enumerate(projection[:, :3]):
            ax.text(*xyz, str(k), fontsize=7)
        radius = max(float(np.ptp(projection[:, :3], axis=0).max()) / 2, 1e-8)
        middle = (projection[:, :3].max(axis=0) + projection[:, :3].min(axis=0)) / 2
        ax.set(xlim=(middle[0]-radius, middle[0]+radius), ylim=(middle[1]-radius, middle[1]+radius),
               zlim=(middle[2]-radius, middle[2]+radius), zlabel="SVD 3")
        ax.set_box_aspect((1, 1, 1))
    else:
        ax.plot(*closed[:, :2].T, color="0.65", linewidth=0.8)
        ax.scatter(*projection[:, :2].T, c=np.arange(n), cmap="twilight", vmin=0, vmax=n)
        for k, xy in enumerate(projection[:, :2]):
            ax.annotate(str(k), xy, xytext=(3, 3), textcoords="offset points", fontsize=7)
        ax.set_aspect("equal", adjustable="datalim")
    ax.set(xlabel="SVD 1", ylabel="SVD 2", title=title)


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def checkpoint_title(row):
    accuracy = "untrained baseline"
    if row["training_accuracy"] is not None:
        accuracy = f"train {row['training_accuracy']:.1%}, validation {row['validation_accuracy']:.1%}"
    return f"{row['architecture'].upper()} · epoch {row['epoch']}\n{accuracy}"


def plot_individual(row, arrays, directory, baseline):
    title = checkpoint_title(row)
    fig = plt.figure(figsize=(11, 5))
    draw_projection(fig.add_subplot(121), arrays["projection"], title)
    draw_projection(fig.add_subplot(122, projection="3d"), arrays["projection"], title, True)
    save_figure(fig, directory / "original_svd.png")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes[0, 0].plot(np.arange(1, len(arrays["singular_values"])+1), arrays["singular_values"], "o-")
    axes[0, 0].set(title="Centered singular value spectrum", xlabel="Component", ylabel="Singular value")
    axes[0, 1].plot(np.arange(1, len(row["svd_explained_variance"])+1), row["svd_explained_variance"], label="Individual")
    axes[0, 1].plot(np.arange(1, len(row["svd_cumulative_variance"])+1), row["svd_cumulative_variance"], label="Cumulative")
    axes[0, 1].set(title="Explained variance", xlabel="Component", ylabel="Fraction", ylim=(0, 1.05))
    axes[0, 1].legend()
    pairs = arrays["paired_spectrum"]
    frequencies = np.arange(1, len(pairs)+1)
    axes[1, 0].bar(frequencies, pairs, label="Learned / analyzed")
    axes[1, 0].plot(frequencies, baseline, "o--", color="tab:orange", label="Random initialization")
    axes[1, 0].axhline(1/len(pairs), color="black", linestyle=":", label="Uniform nonzero pairs")
    axes[1, 0].set(title="Fourier energy (conjugate pairs)", xlabel="Frequency pair m, n−m", ylabel="Energy fraction")
    axes[1, 0].legend(fontsize=8)
    axes[1, 1].plot(frequencies, arrays["fourier_cumulative"], "o-")
    axes[1, 1].plot(frequencies, frequencies / len(pairs), "k:", label="Uniform")
    axes[1, 1].set(title="Cumulative Fourier energy (strongest first)", xlabel="Number of pairs", ylabel="Energy fraction", ylim=(0, 1.05))
    axes[1, 1].legend()
    fig.suptitle(title)
    save_figure(fig, directory / "spectra.png")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for count, (ax, reconstruction) in enumerate(zip(axes, arrays["reconstructions"]), 1):
        u, s, _ = np.linalg.svd(reconstruction, full_matrices=False)
        draw_projection(ax, u[:, :2]*s[:2], f"Filtered: {count} pair(s)\nrelative error {row['reconstruction_errors'][count-1]:.3f}")
    fig.suptitle("Fourier-filtered approximations — circles here are not independent evidence")
    save_figure(fig, directory / "fourier_filtered.png")


def plot_combined(records, primary, output):
    timeline = sorted([r for r in records if r[0]["run"] == str(primary["directory"].resolve())
                       and not r[0]["baseline"]], key=lambda r: r[0]["epoch"])
    if not timeline:
        return
    # Choose observed low/high validation snapshots; do not label an unsupported stage.
    before = min(timeline, key=lambda r: (r[0]["validation_accuracy"], r[0]["epoch"]))
    after = max(timeline, key=lambda r: (r[0]["validation_accuracy"], r[0]["epoch"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, (row, arrays) in zip(axes, [before, after]):
        draw_projection(ax, arrays["projection"], checkpoint_title(row))
    fig.suptitle("Original embeddings: low versus high observed validation accuracy (same run)")
    save_figure(fig, output / "svd_before_after.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (row, arrays) in zip(axes, [before, after]):
        pairs = arrays["paired_spectrum"]
        ax.bar(np.arange(1, len(pairs)+1), pairs)
        ax.axhline(1/len(pairs), color="black", linestyle=":", label="Uniform pairs")
        ax.set(title=checkpoint_title(row), xlabel="Frequency pair", ylabel="Energy fraction", ylim=(0, 1))
        ax.legend()
    save_figure(fig, output / "fourier_before_after.png")
    epochs = [row["epoch"] for row, _ in timeline]
    fig, ax = plt.subplots(figsize=(9, 5))
    for count in [1, 2, 3]:
        ax.plot(epochs, [row[f"top{count}_energy"] for row, _ in timeline], "o-", label=f"Top {count} pair(s)")
    ax.set(xlabel="Epoch", ylabel="Original embedding energy fraction", ylim=(0, 1.05), title="Fourier concentration within the primary run")
    ax.legend()
    save_figure(fig, output / "concentration_over_time.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    history = primary["history"]
    for key, label in [("train_accuracy", "Training"), ("val_accuracy", "Validation")]:
        ax.plot(np.arange(1, len(history[key])+1), history[key], alpha=0.65, label=label)
    ax.plot(epochs, [r[0]["top1_energy"] for r in timeline], "ko-", label="Dominant Fourier pair")
    ax.set(xlabel="Epoch", ylabel="Accuracy / energy fraction", ylim=(0, 1.05), title="Saved accuracies and Fourier concentration (same run)")
    ax.legend()
    save_figure(fig, output / "accuracy_and_concentration.png")
    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter([r[0]["validation_accuracy"] for r in timeline], [r[0]["top1_energy"] for r in timeline], c=epochs, cmap="viridis")
    fig.colorbar(scatter, ax=ax, label="Epoch")
    ax.set(xlabel="Validation accuracy", ylabel="Dominant pair energy fraction", xlim=(0, 1.05), ylim=(0, 1.05), title="Concentration versus validation accuracy (same run)")
    save_figure(fig, output / "concentration_vs_accuracy.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    for key, label in [("group_mean_error", "Mean"), ("group_rms_error", "RMS"), ("group_max_error", "Maximum")]:
        ax.plot(epochs, [r[0][key] if r[0][key] is not None else np.nan for r in timeline], "o-", label=label)
    ax.set(xlabel="Epoch", ylabel="Angular group-law error", title="Original SVD projection; undefined angles omitted")
    ax.legend()
    save_figure(fig, output / "group_law_over_time.png")
    comparison = [before, after]
    comparison += [r for r in records if r[0]["architecture"] == "mlp" and not r[0]["baseline"]][:1]
    comparison += [r for r in records if r[0]["baseline"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    for row, _ in comparison:
        ax.plot([1, 2, 3], row["reconstruction_errors"], "o-", label=f"{row['architecture']} {'random' if row['baseline'] else 'epoch '+str(row['epoch'])}")
    ax.set(xlabel="Strongest Fourier pairs retained", ylabel="Relative Frobenius error", xticks=[1, 2, 3], ylim=(0, 1.05))
    ax.legend()
    save_figure(fig, output / "reconstruction_errors.png")
    fig, axes = plt.subplots(2, len(comparison), figsize=(4*len(comparison), 8), squeeze=False)
    for column, (row, arrays) in enumerate(comparison):
        draw_projection(axes[0, column], arrays["projection"], checkpoint_title(row))
        pairs = arrays["paired_spectrum"]
        axes[1, column].bar(np.arange(1, len(pairs)+1), pairs)
        axes[1, column].axhline(1/len(pairs), linestyle=":", color="black")
        axes[1, column].set(xlabel="Frequency pair", ylabel="Energy fraction", ylim=(0, 1))
    save_figure(fig, output / "architecture_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--num_checkpoints", type=int, default=16, help="Trained checkpoints, plus one random baseline per architecture")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_checkpoints < 7:
        parser.error("--num_checkpoints must be at least 7 to cover the comparisons")
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print("Reading saved histories and selecting checkpoints...", flush=True)
    primary, selected = select_checkpoints(find_runs(args.runs_dir), args.num_checkpoints)
    output_root = args.runs_dir / "embedding_analysis"
    number = 1
    while (output_root / f"run_{number}").exists():
        number += 1
    output = output_root / f"run_{number}"
    output.mkdir(parents=True)
    print(f"Selected {len(selected)} checkpoints; device={device}. Output: {output}", flush=True)
    records, baselines = [], {}
    configuration = {"curve": {"p": 17, "A": 2, "B": 2}, "seed": args.seed, "device": str(device),
                     "primary_run": str(primary["directory"].resolve()),
                     "selection": "Prioritize commutative adaptive Transformer; observed validation targets and epoch coverage, memorizing MLP and comparison Transformer",
                     "angular_radius_tolerance": 1e-8,
                     "stage_labels": "Snapshot descriptions: memorization means train>=0.99 and val<=0.1; transition means train>=0.99 and 0.1<val<0.99 before first perfect validation; generalized means val>=0.99. These are descriptive thresholds, not proof of grokking.",
                     "notes": ["Random baselines are fresh seeded model initializations, not recovered original initial weights.",
                               "Training accuracy is the saved online epoch metric; validation accuracy is the saved end-of-epoch metric.",
                               "Fourier-filtered geometry is constructed; original energy concentration is the evidence.",
                               "Angular metrics discard radii and do not establish a circular original geometry or the full network algorithm.",
                               "Correlation with generalization does not establish causation; negative results are valid."],
                     "checkpoints": [str(c["path"].resolve()) for c in selected]}
    for index, candidate in enumerate(selected, 1):
        path = candidate["path"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["model_config"]
        curve = EllipticCurve(config["A"], config["B"], config["p"])
        generator, order = cyclic_order(curve, checkpoint["point_to_id"], checkpoint["id_to_point"])
        configuration["generator"] = generator
        model = reconstruct_model(checkpoint).to(device)
        architecture = config["model"]
        if architecture not in baselines:
            # Reset the actual architecture using PyTorch's ordinary initialization.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(args.seed)
                if architecture == "mlp":
                    random_model = MLP(config["num_points"], config["seq_length"],
                                       config["embedding_dim"], config["hidden_dim"],
                                       config["num_classes"], num_hidden_layers=config["num_layers"])
                else:
                    random_model = Transformer(config["num_points"], config["embedding_dim"],
                                               config["hidden_dim"], config["num_classes"],
                                               num_heads=config["num_heads"], num_layers=config["num_layers"],
                                               dropout=config["dropout"])
            baseline_weights = random_model.embedding.weight.detach().cpu().numpy()[order]
            baselines[architecture] = analyze_embeddings(baseline_weights)
        weights = model.embedding.weight.detach().cpu().numpy()[order]
        metrics, arrays = analyze_embeddings(weights)
        epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        train_accuracy = history["train_accuracy"][epoch-1]
        val_accuracy = history["val_accuracy"][epoch-1]
        first_perfect = next((i+1 for i, value in enumerate(history["val_accuracy"][:epoch]) if value == 1.0), None)
        if val_accuracy >= 0.99:
            stage = "generalized snapshot"
            if config.get("adaptive_lr") and first_perfect is not None and epoch >= first_perfect + 1000:
                stage = "generalized after adaptive LR reductions"
        elif first_perfect is not None:
            stage = "below perfect after earlier perfect validation"
        elif train_accuracy >= 0.99:
            stage = "memorization / low validation" if val_accuracy <= 0.1 else "generalization transition"
        else:
            stage = "fitting / incomplete memorization"
        row = {"checkpoint_path": str(path.resolve()), "run": str(path.parent.resolve()),
               "architecture": architecture, "epoch": epoch, "baseline": False,
               "stage": stage, "first_perfect_validation_epoch": first_perfect,
               "training_fraction": config["train_fraction"], "split_mode": config.get("split_mode", "random"),
               "weight_decay": config["weight_decay"], "training_accuracy": history["train_accuracy"][epoch-1],
               "validation_accuracy": history["val_accuracy"][epoch-1], **metrics}
        entries = [(row, arrays)]
        if not any(r[0]["baseline"] and r[0]["architecture"] == architecture for r in records):
            base_metrics, base_arrays = baselines[architecture]
            base_row = {**row, **base_metrics, "checkpoint_path": "", "run": "", "epoch": 0, "baseline": True,
                        "training_accuracy": None, "validation_accuracy": None,
                        "stage": "random initialization", "first_perfect_validation_epoch": None}
            configuration.setdefault("baseline_configurations", {})[architecture] = config
            entries.insert(0, (base_row, base_arrays))
        for result, data in entries:
            directory = output / f"{len(records):02d}_{architecture}_epoch_{result['epoch']}"
            directory.mkdir()
            plot_individual(result, data, directory, baselines[architecture][1]["paired_spectrum"])
            np.savez_compressed(directory / "arrays.npz", **data, scalar_to_point_id=np.array(order))
            (directory / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))
            records.append((result, data))
        print(f"{index}/{len(selected)} {path.parent.name}/{path.name}: dominant pair energy {metrics['top1_energy']:.3f}, angular reliable={metrics['angular_reliable']}", flush=True)
    plot_combined(records, primary, output)
    with (output / "results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0][0]))
        writer.writeheader()
        for row, _ in records:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
    (output / "experiment.json").write_text(json.dumps(configuration, indent=2, allow_nan=False))
    print(f"Analysis saved to {output}")


if __name__ == "__main__":
    main()
