"""Compare saved addition models with neural ElGamal decryption; no training.

Selection uses saved train/validation accuracy as a proxy for overall accuracy,
not decryption outcomes. Only selected checkpoints are evaluated. SageMath is
needed by the existing ElGamal constructor for its order checks.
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
from torch.utils.data import DataLoader

from crypto import EllipticCurveElGamal
from data import generate_addition_data_set, generate_decryption_dataset
from ecc import EllipticCurve
from evaluate import neural_addition, evaluate_decryption
from model import MLP, Transformer


def find_checkpoints(runs_dir):
    candidates = []
    for path in sorted(runs_dir.rglob("*.pt")):
        if path.name == "best_checkpoint.pt":
            kind = "best"
        elif path.name == "checkpoint.pt":
            kind = "final"
        elif path.stem.startswith("checkpoint_epoch_"):
            kind = "periodic"
        else:
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["model_config"]
        if config.get("experiment") != "addition":
            continue
        if (config["p"], config["A"], config["B"]) != (17, 2, 2):
            continue
        if config["model"] not in ["mlp", "transformer"]:
            continue
        history = checkpoint["history"]
        epoch = checkpoint["epoch"]
        fraction = config["train_fraction"]
        # These are selection estimates only; actual accuracy is measured below.
        score = (fraction * history["train_accuracy"][epoch - 1]
                 + (1 - fraction) * history["val_accuracy"][epoch - 1])
        candidates.append({"path": path, "model": config["model"],
                           "kind": kind, "score": score})
    return candidates


def select_checkpoints(candidates, count):
    """Balance architecture/checkpoint types and span their saved accuracies."""
    groups = {}
    for candidate in candidates:
        key = (candidate["model"], candidate["kind"])
        groups.setdefault(key, []).append(candidate)
    counts = {key: 0 for key in groups}
    remaining = min(count, len(candidates))
    while remaining > 0:
        for key, group in groups.items():
            if counts[key] < len(group) and remaining > 0:
                counts[key] += 1
                remaining -= 1
    selected = []
    for key, group in groups.items():
        group = sorted(group, key=lambda item: (item["score"], str(item["path"])))
        for index in np.linspace(0, len(group) - 1, counts[key], dtype=int):
            selected.append(group[index])
    return selected


def reconstruct_model(checkpoint):
    config = checkpoint["model_config"]
    if config["model"] == "mlp":
        model = MLP(config["num_points"], config["seq_length"],
                    config["embedding_dim"], config["hidden_dim"],
                    config["num_classes"], num_hidden_layers=config["num_layers"])
    else:
        model = Transformer(config["num_points"], config["embedding_dim"],
                            config["hidden_dim"], config["num_classes"],
                            num_heads=config["num_heads"], num_layers=config["num_layers"],
                            dropout=config["dropout"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def plot_results(rows, filepath):
    fig, ax = plt.subplots(figsize=(8, 6))
    for architecture, marker in [("mlp", "o"), ("transformer", "^")]:
        points = [row for row in rows if row["model_architecture"] == architecture]
        if points:
            ax.scatter([row["addition_accuracy"] for row in points],
                       [row["decryption_accuracy"] for row in points],
                       marker=marker, alpha=0.8, label=architecture.upper(), zorder=3)
    x = np.linspace(0, 1, 201)
    ax.plot(x, x, "k--", label="y = x")
    for n in [3, 5, 7]:
        ax.plot(x, x**n, linestyle=":", label=f"Independent-error reference: y = x^{n}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Overall elliptic curve addition accuracy",
           ylabel="Neural decryption accuracy", title="Neural ElGamal error propagation (p=17)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.text(0.5, 0.01, "Independent-error curves are references, not exact decryption predictions.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(filepath, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs_dir", type=Path, default=Path(__file__).resolve().parent / "runs")
    parser.add_argument("--num_checkpoints", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.num_checkpoints <= 0:
        parser.error("--num_checkpoints must be positive")

    # Small, repeated single-sample predictions run on CPU with one thread.
    torch.set_num_threads(1)
    device = torch.device("cpu")
    candidates = find_checkpoints(args.runs_dir)
    selected = select_checkpoints(candidates, args.num_checkpoints)
    if not selected:
        raise ValueError("No addition checkpoints for p=17, A=2, B=2 were found")
    print(f"Selected {len(selected)} of {len(candidates)} eligible checkpoints.")

    curve = EllipticCurve(2, 2, 17)
    addition_data, point_to_id, id_to_point = generate_addition_data_set(curve)
    crypto = EllipticCurveElGamal(curve, (5, 1))
    decryption_data, _, _ = generate_decryption_dataset(crypto, 1000, seed=args.seed)
    decryption_loader = DataLoader(decryption_data, batch_size=64, shuffle=False)

    output_root = args.runs_dir / "error_propagation"
    number = 1
    output_dir = output_root / f"run_{number}"
    while output_dir.exists():
        number += 1
        output_dir = output_root / f"run_{number}"
    output_dir.mkdir(parents=True)
    metadata = {"curve": {"p": 17, "A": 2, "B": 2}, "generator": [5, 1],
                "seed": args.seed, "decryption_samples": 1000, "addition_samples": 361,
                "device": "cpu", "selection": "Balanced checkpoint types and architectures; saved accuracy quantiles",
                "checkpoints": [str(item["path"].resolve()) for item in selected]}
    (output_dir / "experiment.json").write_text(json.dumps(metadata, indent=4), encoding="utf-8")

    rows = []
    fields = ["checkpoint_path", "model_architecture", "checkpoint_epoch", "training_fraction",
              "weight_decay", "split_mode", "addition_accuracy", "decryption_accuracy"]
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for index, item in enumerate(selected, start=1):
            path = item["path"]
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            config = checkpoint["model_config"]
            if checkpoint["point_to_id"] != point_to_id or checkpoint["id_to_point"] != id_to_point:
                raise ValueError(f"Checkpoint point mappings differ from the shared dataset: {path}")
            model = reconstruct_model(checkpoint)
            correct = 0
            for pair, target in addition_data:
                P, Q = (id_to_point[i] for i in pair.tolist())
                predicted = neural_addition(model, P, Q, point_to_id, id_to_point, device)
                correct += predicted == id_to_point[target.item()]
            addition_accuracy = correct / len(addition_data)
            decryption_accuracy = evaluate_decryption(
                model, curve, decryption_loader, point_to_id, id_to_point, device)
            row = {"checkpoint_path": str(path.resolve()), "model_architecture": config["model"],
                   "checkpoint_epoch": checkpoint["epoch"], "training_fraction": config["train_fraction"],
                   "weight_decay": config["weight_decay"], "split_mode": config.get("split_mode", "random"),
                   "addition_accuracy": addition_accuracy, "decryption_accuracy": decryption_accuracy}
            rows.append(row)
            writer.writerow(row)
            file.flush()
            print(f"{index}/{len(selected)} {path.parent.name}/{path.name}: "
                  f"addition={addition_accuracy:.2%}, decryption={decryption_accuracy:.2%}")
    plot_results(rows, output_dir / "error_propagation.png")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
