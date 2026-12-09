"""Model training, evaluation, and checkpoint management."""

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> tuple[float, float]:

    model.train()

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0

    X: torch.Tensor
    y: torch.Tensor

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        z: torch.Tensor = model(X)
        loss: torch.Tensor = criterion(z, y)

        loss.backward()
        optimizer.step()

        y_pred: torch.Tensor = torch.argmax(z, dim=1)

        batch_size: int = X.size(0)
        correct_predictions: int = int((y_pred == y).sum().item())
        batch_loss: float = float(loss.item()) * batch_size

        total_correct += correct_predictions
        total_loss += batch_loss
        total_samples += batch_size

    average_loss: float = total_loss / total_samples
    accuracy: float = total_correct / total_samples

    return average_loss, accuracy


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> tuple[float, float]:

    model.eval()

    total_loss: float = 0.0
    total_correct: int = 0
    total_samples: int = 0

    X: torch.Tensor
    y: torch.Tensor

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device)
            y = y.to(device)

            z: torch.Tensor = model(X)
            loss: torch.Tensor = criterion(z, y)
            y_pred: torch.Tensor = torch.argmax(z, dim=1)

            batch_size: int = X.size(0)
            correct_predictions: int = int((y_pred == y).sum().item())
            batch_loss: float = float(loss.item()) * batch_size

            total_correct += correct_predictions
            total_loss += batch_loss
            total_samples += batch_size

    average_loss: float = total_loss / total_samples
    accuracy: float = total_correct / total_samples

    return average_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    num_epochs: int,
    device: torch.device,
    start_epoch: int = 0,
    history: dict[str, list[float]] | None = None,
    log_interval: int = 100
) -> dict[str, list[float]]:

    if history is None:
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": []
        }

    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, num_epochs):

        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if (epoch + 1) % log_interval == 0 or epoch + 1 == num_epochs:
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Accuracy: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Accuracy: {val_accuracy:.4f}"
            )

    return history


def save_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    model_config: dict,
    point_to_id: dict,
    id_to_point: dict,
    history: dict[str, list[float]],
    filepath: str
) -> None:

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "model_config": model_config,
        "point_to_id": point_to_id,
        "id_to_point": id_to_point,
        "history": history
    }

    torch.save(checkpoint, filepath)

    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    filepath: str,
    device: torch.device
) -> tuple[
    nn.Module,
    Optimizer,
    int,
    dict,
    dict,
    dict,
    dict[str, list[float]]
]:

    checkpoint: dict = torch.load(
        filepath,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    epoch: int = checkpoint["epoch"]
    model_config: dict = checkpoint["model_config"]
    point_to_id: dict = checkpoint["point_to_id"]
    id_to_point: dict = checkpoint["id_to_point"]
    history: dict[str, list[float]] = checkpoint["history"]

    print(f"Checkpoint loaded from {filepath}")
    print(f"Completed epochs: {epoch}")

    return (
        model,
        optimizer,
        epoch,
        model_config,
        point_to_id,
        id_to_point,
        history
    )