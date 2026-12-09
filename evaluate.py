"""Apply trained neural netwroks to elliptic curve operations"""
import torch
from torch import nn
from ecc import EllipticCurve
from crypto import EllipticCurveElGamal
from torch.utils.data import DataLoader
from pathlib import Path



def neural_addition(
    model: nn.Module,
    P,
    Q,
    point_to_id: dict,
    id_to_point: dict,
    device: torch.device
):
    P_id = point_to_id[P]
    Q_id = point_to_id[Q]

    x = torch.tensor([[P_id, Q_id]], dtype=torch.long, device=device)
    model.eval()

    with torch.no_grad():
        z: torch.Tensor = model(x)

        pred_id: int = int(torch.argmax(z, dim=1).item())
    return id_to_point[pred_id]

def neural_scalar_multiplication(
    model: nn.Module,
    curve: EllipticCurve,
    k: int,
    P,
    point_to_id: dict,
    id_to_point: dict,
    device: torch.device
):
    if k < 0:
        raise ValueError(f"k: {k} must be nonnegative")
    R = curve.O
    Q = P
    while k > 0:
        if k % 2 != 0:
            R = neural_addition(
                model,
                R,
                Q,
                point_to_id,
                id_to_point,
                device
            )
        Q = neural_addition(
            model,
            Q,
            Q,
            point_to_id,
            id_to_point,
            device
        )
        k //= 2

    return R

def neural_decrypt(
    model: nn.Module,
    curve: EllipticCurve,
    C1,
    C2,
    k: int,
    point_to_id: dict,
    id_to_point: dict,
    device: torch.device
):
    S_hat = neural_scalar_multiplication(
        model,
        curve,
        k,
        C1,
        point_to_id,
        id_to_point,
        device
    )
    T = curve.negate(S_hat)
    M_hat = neural_addition(
        model,
        C2,
        T,
        point_to_id,
        id_to_point,
        device
    )
    return M_hat

def evaluate_decryption(
    model: nn.Module,
    curve: EllipticCurve,
    dataloader: DataLoader,
    point_to_id: dict,
    id_to_point: dict,
    device: torch.device
) -> float:

    model.eval()

    total_correct: int = 0
    total_samples: int = 0

    with torch.no_grad():
        for X, y in dataloader:
            for sample, target in zip(X, y):
                C1_id, C2_id, k = sample.tolist()

                C1 = id_to_point[C1_id]
                C2 = id_to_point[C2_id]

                M_hat = neural_decrypt(
                    model,
                    curve,
                    C1,
                    C2,
                    k,
                    point_to_id,
                    id_to_point,
                    device
                )
                M_hat_id = point_to_id[M_hat]

                if M_hat_id == target.item():
                    total_correct += 1
                total_samples += 1

    return total_correct / total_samples

def evaluate_text_decryption(
    model: nn.Module,
    crypto: EllipticCurveElGamal,
    message: str | Path,
    point_to_id: dict,
    id_to_point: dict,
    device: torch.device
) -> tuple[str | None, float, bool]:

    if isinstance(message, Path):
        message = message.read_text(encoding="utf-8")

    k, Q = crypto.generate_keys()
    points = crypto.encode(message)
    ciphertext = [crypto.encrypt(M, Q) for M in points]

    recovered_points = []

    for C1, C2 in ciphertext:
        M_hat = neural_decrypt(
            model,
            crypto.curve,
            C1,
            C2,
            k,
            point_to_id,
            id_to_point,
            device
        )
        recovered_points.append(M_hat)
    
    total_correct: int = 0
    for point, recovered_point in zip(points, recovered_points):
        if point == recovered_point:
            total_correct += 1

    point_accuracy = total_correct / len(points) if points else 1.0
    
    try:
        recovered_message = crypto.decode(recovered_points)
    except (KeyError, ValueError):
        recovered_message = None

    success = recovered_message == message

    return recovered_message, point_accuracy, success