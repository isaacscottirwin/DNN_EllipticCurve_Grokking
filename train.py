"""Model training, evaluation, and checkpoint management."""

from pathlib import Path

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


def best_validation(history):
    """Return best accuracy, its loss, and its one-based epoch."""
    best_accuracy, best_loss, best_epoch = -float("inf"), float("inf"), 0
    for epoch, (accuracy, loss) in enumerate(
        zip(history["val_accuracy"], history["val_loss"]), start=1
    ):
        if accuracy > best_accuracy or (accuracy == best_accuracy and loss < best_loss):
            best_accuracy, best_loss, best_epoch = accuracy, loss, epoch
    return best_accuracy, best_loss, best_epoch


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    num_epochs: int,
    device: torch.device,
    start_epoch: int = 0,
    history: dict[str, list[float]] | None = None,
    log_interval: int = 100,
    run_dir: str | Path | None = None,
    model_config: dict | None = None,
    point_to_id: dict | None = None,
    id_to_point: dict | None = None,
    checkpoint_interval: int = 1000,
    adaptive_lr: bool = False
) -> dict[str, list[float]]:

    if history is None:
        history = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": []
        }

    if checkpoint_interval < 0:
        raise ValueError("Checkpoint interval must be nonnegative")

    first_perfect_epoch = None
    if adaptive_lr:
        history.setdefault("learning_rate", [])
        for epoch, accuracy in enumerate(history["val_accuracy"], start=1):
            if accuracy == 1.0:
                first_perfect_epoch = epoch
                break

    best_accuracy, best_loss, best_epoch = best_validation(history)
    if run_dir is not None:
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        best_path = run_dir / "best_checkpoint.pt"
        if start_epoch > 0 and best_path.exists():
            # A periodic checkpoint may precede a better saved model in this run.
            saved_best = torch.load(best_path, map_location="cpu", weights_only=True)
            accuracy, loss, epoch = best_validation(saved_best["history"])
            if accuracy > best_accuracy or (accuracy == best_accuracy and loss < best_loss):
                best_accuracy, best_loss, best_epoch = accuracy, loss, epoch
        elif start_epoch > 0 and best_epoch == start_epoch:
            # An older checkpoint may itself contain the best weights so far.
            save_checkpoint(model, optimizer, start_epoch, model_config,
                            point_to_id, id_to_point, history, str(best_path))

    criterion = nn.CrossEntropyLoss()

    for epoch in range(start_epoch, num_epochs):
        if adaptive_lr:
            # Record the rate used for this epoch, before any end-of-epoch change.
            history["learning_rate"].append(optimizer.param_groups[0]["lr"])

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

        if adaptive_lr:
            reduce_lr = False
            if first_perfect_epoch is None and val_accuracy == 1.0:
                first_perfect_epoch = epoch + 1
                reduce_lr = True
            elif first_perfect_epoch is not None and epoch + 1 == first_perfect_epoch + 1000:
                reduce_lr = True
            if reduce_lr:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.1
                print(f"Epoch {epoch + 1}: learning rate reduced to {optimizer.param_groups[0]['lr']:.6g}")

        if val_accuracy > best_accuracy or (val_accuracy == best_accuracy and val_loss < best_loss):
            best_accuracy, best_loss, best_epoch = val_accuracy, val_loss, epoch + 1
            if run_dir is not None:
                save_checkpoint(model, optimizer, epoch + 1, model_config,
                                point_to_id, id_to_point, history, str(best_path))

        if run_dir is not None and checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
            save_checkpoint(model, optimizer, epoch + 1, model_config,
                            point_to_id, id_to_point, history,
                            str(run_dir / f"checkpoint_epoch_{epoch + 1}.pt"))

        if (epoch + 1) % log_interval == 0 or epoch + 1 == num_epochs:
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Accuracy: {train_accuracy:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Accuracy: {val_accuracy:.4f}"
            )

    if best_epoch:
        print(f"Best validation accuracy: {best_accuracy:.2%} at epoch {best_epoch} "
              f"(loss: {best_loss:.4f})")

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