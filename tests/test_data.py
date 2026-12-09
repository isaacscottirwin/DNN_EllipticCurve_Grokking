import functools
import operator

import torch
from conftest import MULTIPLES
from data import (
    create_point_mapping,
    generate_addition_data_set,
    generate_decryption_dataset,
    generate_discrete_log_dataset,
    split_dataset,
)


def test_mapping_and_addition_labels(curve):
    dataset, forward, reverse = generate_addition_data_set(curve)
    X, y = dataset.tensors
    assert X.shape == (361, 2) and y.shape == (361,)
    assert X.dtype == y.dtype == torch.long
    assert set(forward) == set(MULTIPLES)
    assert forward[None] == 0
    assert create_point_mapping(curve) == (forward, reverse)
    assert all(reverse[i] == P for P, i in forward.items())
    for row, label in zip(X.tolist(), y.tolist()):
        a, b = (MULTIPLES.index(reverse[i]) for i in row)
        assert reverse[label] == MULTIPLES[(a + b) % 19]


def test_discrete_log_labels(crypto):
    dataset, _, reverse = generate_discrete_log_dataset(crypto.curve, crypto.G)
    X, y = dataset.tensors
    assert X.shape == (19, 1) and y.tolist() == list(range(19))
    assert [reverse[i] for [i] in X.tolist()] == MULTIPLES


def test_decryption_data_and_reproducibility(crypto):
    dataset, _, reverse = generate_decryption_dataset(crypto, 12, seed=7)
    X, y = dataset.tensors
    assert X.shape == (12, 3) and y.shape == (12,)
    assert X.dtype == y.dtype == torch.long
    for (c1, c2, k), label in zip(X.tolist(), y.tolist()):
        assert 1 <= k < 19
        r, s = MULTIPLES.index(reverse[c1]), MULTIPLES.index(reverse[c2])
        assert 1 <= r < 19
        assert reverse[label] == MULTIPLES[(s - k*r) % 19]
    same, _, _ = generate_decryption_dataset(crypto, 12, seed=7)
    other, _, _ = generate_decryption_dataset(crypto, 12, seed=8)
    assert all(torch.equal(a, b) for a, b in zip(dataset.tensors, same.tensors))
    assert not torch.equal(X, other.tensors[0])


def test_split():
    dataset = torch.utils.data.TensorDataset(torch.arange(11))
    parts = split_dataset(dataset, 0.5, 42)
    assert [len(p) for p in parts] == [5, 3, 3]
    indices = [p.indices for p in parts]
    assert sorted(functools.reduce(operator.iadd, indices, [])) == list(range(11))
    assert indices == [p.indices for p in split_dataset(dataset, 0.5, 42)]
    assert indices != [p.indices for p in split_dataset(dataset, 0.5, 43)]
