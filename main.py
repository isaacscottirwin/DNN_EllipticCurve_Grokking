"""Run elliptic curve grokking experiments."""

import argparse
import copy
import json
import random
from pathlib import Path

import gmpy2
import numpy as np
import torch
from crypto import EllipticCurveElGamal
from data import (
    enumerate_points,
    generate_addition_data_set,
    generate_decryption_dataset,
    generate_discrete_log_dataset,
    split_dataset,
    split_addition_dataset,
)
from ecc import EllipticCurve
from evaluate import evaluate_decryption, evaluate_text_decryption
from model import MLP, Transformer
from torch import nn
from torch.utils.data import DataLoader
from train import best_validation, evaluate, load_checkpoint, save_checkpoint, train_model
from visualize import (
    plot_addition_heatmap,
    plot_decryption_results,
    plot_embeddings,
    plot_training_history,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Elliptic Curve Grokking Experiments"
    )

    # Experiment configuration
    parser.add_argument(
        "--experiment",
        type=str,
        choices=["addition", "discrete_log", "decryption"],
        default="addition"
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["mlp", "transformer"],
        default="mlp"
    )

    # Elliptic curve parameters
    parser.add_argument("--p", type=int, default=17)
    parser.add_argument("--A", type=int, default=2)
    parser.add_argument("--B", type=int, default=2)

    # Model hyperparameters
    parser.add_argument("--embedding_dim", type=int, default=32)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)

    # Training hyperparameters
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--adaptive_lr", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--train_fraction", type=float, default=0.4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_epochs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split_mode", choices=["random", "commutative"], default="random")

    # Evaluation parameters
    parser.add_argument(
        "--num_decryption_samples", type=int, default=1000
    )
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--message", type=str, default="Hello world!")
    parser.add_argument("--message_file", type=str, default=None)

    # Checkpoint configuration
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint_interval", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, default="runs")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def select_generator(curve: EllipticCurve):
    N = int(curve.curve_order())

    best_G = None
    best_order = 0

    for P in enumerate_points(curve):
        if P == curve.O:
            continue

        n = int(curve.point_order(P))

        if gmpy2.is_prime(n) and N % n**2 != 0 and n > best_order:
            best_G = P
            best_order = n

    if best_G is None:
        raise ValueError("No suitable generator found")

    return best_G


def main() -> None:
    args = parse_args()

    # Validate arguments
    if args.resume and args.checkpoint is None:
        raise ValueError("Resuming requires a checkpoint filepath")

    if not 0 < args.train_fraction < 1:
        raise ValueError("Training fraction must be between 0 and 1")

    if args.num_epochs <= 0:
        raise ValueError("Number of epochs must be positive")

    if args.batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if args.log_interval <= 0:
        raise ValueError("Log interval must be positive")

    if args.num_decryption_samples <= 0:
        raise ValueError("Number of decryption samples must be positive")

    if args.checkpoint_interval < 0:
        raise ValueError("Checkpoint interval must be nonnegative")

    if args.experiment == "discrete_log" and args.split_mode == "commutative":
        raise ValueError("Commutative splitting requires an addition dataset")

    # Initialize randomness and device
    set_seed(args.seed)

    device = get_device()
    print(f"Using device: {device}")

    # Initialize elliptic curve
    curve = EllipticCurve(A=args.A, B=args.B, p=args.p)

    points = enumerate_points(curve)
    num_points = len(points)

    print(f"Curve order: {num_points}")

    # Select generator when needed
    G = None
    n = None

    if args.experiment in ["discrete_log", "decryption"]:
        G = select_generator(curve)
        n = int(curve.point_order(G))

        print(f"Generator: {G}")
        print(f"Generator order: {n}")

    # Generate dataset
    if args.experiment in ["addition", "decryption"]:
        dataset, point_to_id, id_to_point = (
            generate_addition_data_set(curve)
        )

        seq_length = 2
        num_classes = num_points

    else:
        dataset, point_to_id, id_to_point = (
            generate_discrete_log_dataset(curve, G)
        )

        seq_length = 1
        num_classes = n

    # Split dataset
    if args.split_mode == "commutative":
        train_dataset, val_dataset, test_dataset = split_addition_dataset(
            dataset, args.train_fraction, args.seed
        )
    else:
        train_dataset, val_dataset, test_dataset = split_dataset(
            dataset, args.train_fraction, args.seed
        )

    if min(
        len(train_dataset),
        len(val_dataset),
        len(test_dataset)
    ) == 0:
        raise ValueError("Training, validation, and test sets must be nonempty")

    # Initialize dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    print(f"Total samples: {len(dataset)}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")
    print(f"Number of classes: {num_classes}")

    # Initialize model
    if args.model == "mlp":
        model = MLP(
            num_points=num_points,
            seq_length=seq_length,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes,
            num_hidden_layers=args.num_layers
        )

    else:
        model = Transformer(
            num_points=num_points,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            num_classes=num_classes,
            num_heads=args.num_heads,
            num_layers=args.num_layers,
            dropout=args.dropout
        )

    model = model.to(device)

    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    num_parameters = sum(
        param.numel()
        for param in model.parameters()
        if param.requires_grad
    )

    print(f"Model: {args.model}")
    print(f"Trainable parameters: {num_parameters:,}")

    # Initialize checkpoint information
    start_epoch = 0
    history = None

    model_config = vars(args).copy()
    model_config["num_points"] = num_points
    model_config["num_classes"] = num_classes
    model_config["seq_length"] = seq_length
    model_config["G"] = G
    if args.adaptive_lr:
        model_config["adaptive_lr_schedule"] = {"factor": 0.1, "delay_epochs": 1000}

    # Load checkpoint
    if args.checkpoint is not None:
        (
            model,
            optimizer,
            start_epoch,
            saved_config,
            saved_point_to_id,
            saved_id_to_point,
            history
        ) = load_checkpoint(
            model,
            optimizer,
            args.checkpoint,
            device
        )

        if args.resume and saved_config.get("adaptive_lr", False) != args.adaptive_lr:
            raise ValueError("Checkpoint configuration mismatch: adaptive_lr")

        # Older checkpoints used random splitting.
        if saved_config.get("split_mode", "random") != args.split_mode:
            raise ValueError("Checkpoint configuration mismatch: split_mode")

        # Verify checkpoint compatibility
        config_keys = [
            "model",
            "p",
            "A",
            "B",
            "embedding_dim",
            "hidden_dim",
            "num_layers",
            "num_points",
            "num_classes",
            "seq_length",
            "train_fraction",
            "seed"
        ]

        if args.model == "transformer":
            config_keys.extend(["num_heads", "dropout"])

        if args.experiment == "discrete_log":
            config_keys.append("G")

        for key in config_keys:
            if saved_config[key] != model_config[key]:
                raise ValueError(
                    f"Checkpoint configuration mismatch: {key}"
                )

        if saved_point_to_id != point_to_id:
            raise ValueError("Checkpoint point mapping mismatch")

        if saved_id_to_point != id_to_point:
            raise ValueError("Checkpoint reverse mapping mismatch")

        if args.resume and args.num_epochs < start_epoch:
            raise ValueError(
                "Requested epochs cannot be less than completed epochs"
            )

    # Create output directory
    output_dir = Path(args.output_dir)

    run_name = (
        f"{args.experiment}_{args.model}_"
        f"p{args.p}_A{args.A}_B{args.B}_"
        f"emb{args.embedding_dim}_"
        f"hidden{args.hidden_dim}_"
        f"layers{args.num_layers}_"
        f"lr{args.learning_rate}_"
        f"wd{args.weight_decay}_"
        f"fraction{args.train_fraction}_"
        f"epochs{args.num_epochs}_"
        f"seed{args.seed}"
    )

    if args.split_mode == "commutative":
        run_name += "_commutative"
    if args.adaptive_lr:
        run_name += "_adaptive_lr"

    if args.checkpoint and args.resume:
        run_dir = Path(args.checkpoint).parent
        run_dir.mkdir(parents=True, exist_ok=True)
    elif args.checkpoint:
        run_name += f"_evaluation_epoch_{start_epoch}"
        run_dir = output_dir / run_name
        suffix = 1
        while run_dir.exists():
            run_dir = output_dir / f"{run_name}_{suffix}"
            suffix += 1
        run_dir.mkdir(parents=True)
    else:
        run_dir = output_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

    # Train from scratch or resume
    if args.checkpoint is None or args.resume:
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            num_epochs=args.num_epochs,
            device=device,
            start_epoch=start_epoch,
            history=history,
            log_interval=args.log_interval,
            run_dir=run_dir,
            model_config=model_config,
            point_to_id=point_to_id,
            id_to_point=id_to_point,
            checkpoint_interval=args.checkpoint_interval,
            adaptive_lr=args.adaptive_lr
        )

    # Save checkpoint
    checkpoint_path = run_dir / "checkpoint.pt"

    if args.checkpoint is None or args.resume:
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=len(history["train_loss"]),
            model_config=model_config,
            point_to_id=point_to_id,
            id_to_point=id_to_point,
            history=history,
            filepath=str(checkpoint_path)
        )

    # Evaluate test dataset
    criterion = nn.CrossEntropyLoss()

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print("\nFinal Model Test Results")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2%}")

    results = {
        "experiment": args.experiment,
        "model": args.model,
        "num_parameters": num_parameters,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    }

    if args.checkpoint is not None:
        results["source_checkpoint"] = str(Path(args.checkpoint).resolve())
        results["checkpoint_epoch"] = start_epoch

    # Keep the legacy top-level test metrics for the final/loaded model.
    results["final"] = {
        "epoch": len(history["train_loss"]),
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    }
    results["best"] = None
    best_dir = Path(args.checkpoint).parent if args.checkpoint and not args.resume else run_dir
    best_path = best_dir / "best_checkpoint.pt"
    if best_path.exists():
        best_checkpoint = torch.load(best_path, map_location=device, weights_only=True)
        best_model = copy.deepcopy(model)
        best_model.load_state_dict(best_checkpoint["model_state_dict"])
        best_test_loss, best_test_accuracy = evaluate(best_model, test_loader, criterion, device)
        best_accuracy, best_loss, best_epoch = best_validation(best_checkpoint["history"])
        results["best"] = {
            "epoch": best_epoch,
            "val_accuracy": best_accuracy,
            "val_loss": best_loss,
            "test_loss": best_test_loss,
            "test_accuracy": best_test_accuracy
        }
        print(f"\nBest Model Test Results (epoch {best_epoch})")
        print(f"Test loss: {best_test_loss:.4f}")
        print(f"Test accuracy: {best_test_accuracy:.2%}")
        del best_model, best_checkpoint
    else:
        print("Best checkpoint unavailable; historical best weights were not saved.")

    # Experiment 3: Neural decryption
    if args.experiment == "decryption":
        crypto = EllipticCurveElGamal(curve, G)

        decryption_dataset, _, _ = generate_decryption_dataset(
            crypto,
            args.num_decryption_samples,
            args.seed
        )

        decryption_loader = DataLoader(
            decryption_dataset,
            batch_size=args.batch_size,
            shuffle=False
        )

        decryption_accuracy = evaluate_decryption(
            model,
            curve,
            decryption_loader,
            point_to_id,
            id_to_point,
            device
        )

        print("\nNeural Decryption Results")
        print(f"Decryption accuracy: {decryption_accuracy:.2%}")

        results["decryption_accuracy"] = decryption_accuracy

        # Text decryption
        if n >= 16:
            message = (
                Path(args.message_file)
                if args.message_file is not None
                else args.message
            )

            recovered_message, point_accuracy, success = (
                evaluate_text_decryption(
                    model,
                    crypto,
                    message,
                    point_to_id,
                    id_to_point,
                    device
                )
            )

            print("\nText Decryption Results")
            print(f"Point accuracy: {point_accuracy:.2%}")
            print(f"Complete recovery: {success}")

            if recovered_message is not None:
                print(f"Recovered text: {recovered_message[:200]}")

                recovered_path = run_dir / "recovered_message.txt"
                recovered_path.write_text(
                    recovered_message,
                    encoding="utf-8"
                )

            else:
                print("Recovered points could not be decoded")

            results["text_point_accuracy"] = point_accuracy
            results["text_recovery_success"] = success

        else:
            print("Text decryption skipped: subgroup too small")

    # Save numerical results
    with open(run_dir / "results.json", "w") as file:
        json.dump(results, file, indent=4)

    # Save training history
    with open(run_dir / "history.json", "w") as file:
        json.dump(history, file, indent=4)

    # Training history visualization
    plot_training_history(
        history,
        title=f"{args.model.upper()} - {args.experiment}",
        filepath=str(run_dir / "training_history.png")
    )

    # Embedding visualization
    if args.embedding_dim >= 2 and num_points >= 2:
        plot_embeddings(
            model,
            id_to_point,
            filepath=str(run_dir / "embeddings.png")
        )

    # Addition heatmap
    if args.experiment in ["addition", "decryption"]:
        plot_addition_heatmap(
            model,
            curve,
            point_to_id,
            id_to_point,
            device,
            filepath=str(run_dir / "addition_heatmap.png")
        )

    # Decryption visualization
    if args.experiment == "decryption":
        plot_decryption_results(
            {
                args.model.upper(): {
                    "addition_accuracy": test_accuracy,
                    "decryption_accuracy": decryption_accuracy
                }
            },
            filepath=str(run_dir / "decryption_results.png")
        )

    print(f"\nResults saved to: {run_dir}")


if __name__ == "__main__":
    main()