"""Dataset generation and train/test splitting."""

import numpy as np
import torch
from crypto import EllipticCurveElGamal
from ecc import EllipticCurve
from torch.utils.data import Subset, TensorDataset, random_split


def enumerate_points(curve: EllipticCurve):
    points = [curve.O]
    prime = curve.p
    for x in range(prime):
        for y in range(prime):
            if curve.is_point_on_curve((x, y)):
                points.append((x, y))
    return points

def create_point_mapping(curve: EllipticCurve):
    points = enumerate_points(curve)

    point_to_id = {}
    id_to_point = {}
    for i, P in enumerate(points):
        point_to_id[P] = i
        id_to_point[i] = P
    return point_to_id, id_to_point


def generate_addition_data_set(curve: EllipticCurve):
    point_to_id,id_to_point = create_point_mapping(curve)

    X = []
    y = []
    for P in point_to_id:
        for Q in point_to_id:
            R = curve.addition(P, Q)
            X.append([point_to_id[P], point_to_id[Q]])
            y.append(point_to_id[R])

    X = torch.tensor(X, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)

    return TensorDataset(X, y), point_to_id, id_to_point

def generate_discrete_log_dataset(curve: EllipticCurve, G):
    point_to_id, id_to_point = create_point_mapping(curve)

    X = []
    y = []
    n = int(curve.point_order(G))
    for k in range(n):
        Q = curve.scalar_multiplication(k, G)
        X.append([point_to_id[Q]])
        y.append(k)

    X = torch.tensor(X, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)

    return TensorDataset(X, y), point_to_id, id_to_point

def generate_decryption_dataset(crypto: EllipticCurveElGamal, num_samples, seed=42):
    point_to_id, id_to_point = create_point_mapping(crypto.curve)
    rng = np.random.default_rng(seed)

    X = []
    y = []
    n = int(crypto.n)
    curve = crypto.curve
    G = crypto.G
    for _ in range(num_samples):
        k = int(rng.integers(1, n))
        Q = curve.scalar_multiplication(k, G)
        m = int(rng.integers(0, n))
        M = curve.scalar_multiplication(m, G)
        r = int(rng.integers(1, n))
        C_1 = curve.scalar_multiplication(r, G)
        C_2 = curve.addition(M, curve.scalar_multiplication(r, Q))
        X.append([point_to_id[C_1], point_to_id[C_2], k])
        y.append(point_to_id[M])

    X = torch.tensor(X, dtype=torch.long)
    y = torch.tensor(y, dtype=torch.long)

    return TensorDataset(X, y), point_to_id, id_to_point

def split_dataset(dataset, train_fraction, seed):
    N = len(dataset)
    N_train = int(N * train_fraction)
    N_val = (N - N_train) // 2
    N_test = N - N_train - N_val
    generator = torch.Generator().manual_seed(seed)
    train, val, test = random_split(
        dataset,
        [N_train, N_val, N_test],
        generator=generator
    )
    return train, val, test


def split_addition_dataset(dataset, train_fraction, seed):
    """Keep both orders of each point pair in the same subset."""
    groups = {}
    for index, (pair, _) in enumerate(dataset):
        p_id, q_id = pair.tolist()
        key = (min(p_id, q_id), max(p_id, q_id))
        groups.setdefault(key, []).append(index)

    groups = list(groups.values())
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(groups), generator=generator).tolist()
    N_train = int(len(groups) * train_fraction)
    N_val = (len(groups) - N_train) // 2

    subsets = []
    for group_ids in [order[:N_train], order[N_train:N_train + N_val],
                      order[N_train + N_val:]]:
        indices = []
        for group_id in group_ids:
            indices.extend(groups[group_id])
        subsets.append(Subset(dataset, indices))

    return subsets[0], subsets[1], subsets[2]
