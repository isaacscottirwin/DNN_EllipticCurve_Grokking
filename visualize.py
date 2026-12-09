"""Planned mathematical and experimental visualizations.

Mathematics: elliptic curves over real numbers and finite fields; geometric point
addition and doubling; cyclic subgroups and point orders; addition-table
heatmaps; scalar multiplication mappings; encryption/decryption demonstrations.

Experiments: training/testing accuracy and loss curves; weight norm evolution;
neural network embeddings using PCA; confusion matrices; decryption accuracy
and error accumulation. Implementations will be added later.
"""
import matplotlib.pyplot as plt
import numpy as np
import torch
from ecc import EllipticCurve
from evaluate import neural_addition
from sklearn.decomposition import PCA
from torch import nn


def plot_training_history(
    history: dict[str, list[float]],
    title: str,
    filepath: str | None = None
) -> None:

    train_accuracy = history["train_accuracy"]
    val_accuracy = history["val_accuracy"]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]

    num_epochs = len(train_accuracy)
    epochs = range(1, num_epochs + 1)

    plt.figure(figsize=(14, 5))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_accuracy, label="Training Accuracy")
    plt.plot(epochs, val_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel(r"$\text{Accuracy} = \frac{\text{Correct}}{\text{Total}}$")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xscale("log")

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xscale("log")

    plt.suptitle(title)
    plt.tight_layout()

    if filepath is not None:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()

def plot_model_comparison(
    histories: dict[str, dict[str, list[float]]],
    title: str,
    filepath: str | None = None
) -> None:

    plt.figure(figsize=(14, 5))

    # Validation accuracy
    plt.subplot(1, 2, 1)

    for name, history in histories.items():
        val_accuracy = history["val_accuracy"]
        epochs = range(1, len(val_accuracy) + 1)

        plt.plot(epochs, val_accuracy, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xscale("log")

    # Validation loss
    plt.subplot(1, 2, 2)

    for name, history in histories.items():
        val_loss = history["val_loss"]
        epochs = range(1, len(val_loss) + 1)

        plt.plot(epochs, val_loss, label=name)

    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Validation Loss Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xscale("log")

    plt.suptitle(title)
    plt.tight_layout()

    if filepath is not None:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_embeddings(
    model: nn.Module,
    id_to_point: dict,
    filepath: str | None = None
) -> None:

    embeddings = model.embedding.weight.detach().cpu().numpy()

    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))

    plt.scatter(
        reduced_embeddings[:, 0],
        reduced_embeddings[:, 1],
        alpha=0.8
    )

    for i, point in id_to_point.items():
        x, y = reduced_embeddings[i]
        label = "O" if point is None else str(point)

        plt.annotate(
            label,
            (x, y),
            fontsize=8,
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.title("PCA of Learned Elliptic Curve Embeddings")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if filepath is not None:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_addition_heatmap(
    model: nn.Module,
    curve: EllipticCurve,
    point_to_id: dict,
    id_to_point: dict,
    device: torch.device,
    filepath: str | None = None
) -> None:

    num_points = len(point_to_id)
    heatmap = np.zeros((num_points, num_points))

    for i in range(num_points):
        for j in range(num_points):

            P = id_to_point[i]
            Q = id_to_point[j]

            R = curve.addition(P, Q)

            R_hat = neural_addition(
                model,
                P,
                Q,
                point_to_id,
                id_to_point,
                device
            )

            heatmap[i, j] = int(R == R_hat)

    plt.figure(figsize=(10, 8))

    plt.imshow(
        heatmap,
        cmap="RdYlGn",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    plt.colorbar(ticks=[0, 1], label="Correct Prediction")
    plt.xlabel("Point Q ID")
    plt.ylabel("Point P ID")

    accuracy = np.mean(heatmap)

    plt.title(
        f"Point Addition Accuracy Heatmap\n"
        f"Overall Accuracy: {accuracy:.2%}"
    )

    plt.tight_layout()

    if filepath is not None:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()


def plot_decryption_results(
    results: dict[str, dict[str, float]],
    filepath: str | None = None
) -> None:

    model_names = list(results.keys())

    addition_accuracy = [
        results[name]["addition_accuracy"]
        for name in model_names
    ]

    decryption_accuracy = [
        results[name]["decryption_accuracy"]
        for name in model_names
    ]

    x = np.arange(len(model_names))
    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        x - width / 2,
        addition_accuracy,
        width,
        label="Point Addition Accuracy"
    )

    plt.bar(
        x + width / 2,
        decryption_accuracy,
        width,
        label="Decryption Accuracy"
    )

    plt.xticks(x, model_names)
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.title("Point Addition vs. Neural Decryption Accuracy")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if filepath is not None:
        plt.savefig(filepath, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close()