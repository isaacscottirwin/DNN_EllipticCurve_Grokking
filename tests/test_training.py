import math

import pytest
import torch
from model import MLP, Transformer
from torch.utils.data import DataLoader, TensorDataset
from train import evaluate, load_checkpoint, save_checkpoint, train_model


@pytest.mark.parametrize("architecture", ["mlp", "transformer"])
def test_forward_shape(architecture):
    if architecture == "mlp":
        model = MLP(19, 2, 4, 8, 19, num_hidden_layers=1)
    else:
        model = Transformer(19, 4, 8, 19, num_heads=2, num_layers=1)
    assert model(torch.tensor([[0, 1], [2, 3], [18, 0]])).shape == (3, 19)


def test_one_epoch_and_checkpoint(tmp_path):
    torch.manual_seed(4)
    model = MLP(3, 2, 4, 8, 3, num_hidden_layers=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    loader = DataLoader(TensorDataset(torch.tensor([[0, 0], [0, 1], [1, 1], [2, 0]]),
                                    torch.tensor([0, 1, 2, 2])), batch_size=2)
    cpu = torch.device("cpu")
    before = model.embedding.weight.detach().clone()
    history = train_model(model, loader, loader, optimizer, 1, cpu)
    assert all(len(values) == 1 and math.isfinite(values[0]) for values in history.values())
    assert not torch.equal(before, model.embedding.weight)
    loss, accuracy = evaluate(model, loader, torch.nn.CrossEntropyLoss(), cpu)
    assert math.isfinite(loss) and 0 <= accuracy <= 1

    checkpoint = tmp_path / "tiny.pt"
    mapping = {None: 0, (5, 1): 1}
    reverse = {0: None, 1: (5, 1)}
    save_checkpoint(model, optimizer, 1, {"name": "tiny"}, mapping, reverse, history, str(checkpoint))
    restored = MLP(3, 2, 4, 8, 3, num_hidden_layers=1)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.5)
    result = load_checkpoint(restored, restored_optimizer, str(checkpoint), cpu)
    assert result[2:] == (1, {"name": "tiny"}, mapping, reverse, history)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b)
    assert restored_optimizer.param_groups[0]["lr"] == 0.01
    for old, new in zip(optimizer.state.values(), restored_optimizer.state.values()):
        for key in old:
            torch.testing.assert_close(old[key], new[key])
    assert evaluate(restored, loader, torch.nn.CrossEntropyLoss(), cpu) == (loss, accuracy)
