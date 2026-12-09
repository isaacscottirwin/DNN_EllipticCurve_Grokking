import pytest
import torch
from evaluate import (
    evaluate_decryption,
    evaluate_text_decryption,
    neural_addition,
    neural_decrypt,
    neural_scalar_multiplication,
)
from torch.utils.data import DataLoader, TensorDataset

CPU = torch.device("cpu")


def test_neural_operations(curve, oracle_model, mappings):
    forward, reverse = mappings
    assert neural_addition(oracle_model, (5, 1), (6, 3), forward, reverse, CPU) == (10, 6)
    for k, P, expected in [(0, (5, 1), None), (7, (5, 1), (0, 6)),
                           (19, (5, 1), None), (3, None, None)]:
        assert neural_scalar_multiplication(oracle_model, curve, k, P, forward, reverse, CPU) == expected
    with pytest.raises(ValueError):
        neural_scalar_multiplication(oracle_model, curve, -1, (5, 1), forward, reverse, CPU)
    assert neural_decrypt(oracle_model, curve, (10, 6), (16, 13), 7, forward, reverse, CPU) == (3, 1)


def test_decryption_accuracy(curve, oracle_model, mappings):
    # Exponent IDs: plaintexts 6-7*3=4, 5-2*2=1, 2-1*2=0 (mod 19).
    X = torch.tensor([[3, 6, 7], [2, 5, 2], [2, 2, 1]])
    forward, reverse = mappings
    for labels, expected in [([4, 1, 0], 1.0), ([4, 1, 2], 2/3), ([5, 2, 3], 0.0)]:
        loader = DataLoader(TensorDataset(X, torch.tensor(labels)), batch_size=2)
        assert evaluate_decryption(oracle_model, curve, loader, forward, reverse, CPU) == pytest.approx(expected)


def test_text_success_and_failure(crypto, oracle_model, mappings, monkeypatch, tmp_path):
    monkeypatch.setattr("crypto.secrets.randbelow", lambda n: 2)
    forward, reverse = mappings
    message_file = tmp_path / "message.txt"
    message_file.write_text("Aé", encoding="utf-8")
    for message, expected in [(message_file, "Aé"), ("", "")]:
        assert evaluate_text_decryption(oracle_model, crypto, message, forward, reverse, CPU) == (expected, 1.0, True)

    class ConstantModel(torch.nn.Module):
        def __init__(self, prediction):
            super().__init__()
            self.prediction = prediction

        def forward(self, x):
            return torch.nn.functional.one_hot(torch.full((len(x),), self.prediction), 19).float()

    # 0G decodes to NUL (wrong but valid text); 16G cannot be decoded.
    assert evaluate_text_decryption(ConstantModel(0), crypto, "A", forward, reverse, CPU) == ("\0", 0.0, False)
    assert evaluate_text_decryption(ConstantModel(16), crypto, "A", forward, reverse, CPU) == (None, 0.0, False)
