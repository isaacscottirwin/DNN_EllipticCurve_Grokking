"""Independent Fourier characters and small group checks; no trained models."""
import numpy as np
import pytest

from embedding_analysis import analyze_embeddings, angular_consistency, cyclic_order, select_checkpoints


def circle(frequency=3):
    theta = 2 * np.pi * frequency * np.arange(19) / 19
    return np.column_stack([np.cos(theta), np.sin(theta), np.zeros(19)])


def test_fourier_normalization_symmetry_and_exact_reconstruction():
    weights = circle() + np.array([4.0, -7.0, 2.0])
    metrics, arrays = analyze_embeddings(weights)
    assert arrays["fourier_spectrum"].sum() == pytest.approx(1)
    assert arrays["paired_spectrum"].sum() == pytest.approx(1)
    assert metrics["dominant_frequency"] == 3
    assert metrics["top1_energy"] == pytest.approx(1)
    assert metrics["svd_explained_variance"][:2] == pytest.approx([0.5, 0.5])
    coefficients = arrays["fourier_coefficients"]
    np.testing.assert_allclose(coefficients[1:], coefficients[:0:-1].conj(), atol=1e-12)
    np.testing.assert_allclose(arrays["reconstructions"][0], circle(), atol=1e-12)
    assert metrics["reconstruction_errors"] == pytest.approx([0, 0, 0], abs=1e-12)


def test_multiple_frequency_energies_and_reconstruction_errors():
    weights = np.column_stack([circle(2)[:, :2] * 3, circle(5)[:, :2] * 2, circle(7)[:, :2]])
    metrics, arrays = analyze_embeddings(weights)
    assert metrics["top1_energy"] == pytest.approx(9/14)
    assert metrics["top2_energy"] == pytest.approx(13/14)
    assert metrics["top3_energy"] == pytest.approx(1)
    assert metrics["reconstruction_errors"] == pytest.approx([np.sqrt(5/14), np.sqrt(1/14), 0], abs=1e-12)
    np.testing.assert_allclose(arrays["reconstructions"][2], weights, atol=1e-12)


def test_group_law_all_pairs_rotation_reflection_and_wrong_order():
    points = circle(7)[:, :2]
    angle = 0.72
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for reflection in [1, -1]:
        metrics = angular_consistency((points * [1, reflection]) @ rotation)
        assert metrics["angular_reliable"]
        assert metrics["best_character"] in [7, 12]
        for key in ["group_mean_error", "group_rms_error", "group_max_error", "character_fit_error"]:
            assert metrics[key] < 1e-12
    points[[1, 2]] = points[[2, 1]]
    assert angular_consistency(points)["group_rms_error"] > 0.1


def test_zero_energy_and_near_zero_radius():
    metrics, arrays = analyze_embeddings(np.ones((19, 4)))
    assert metrics["zero_energy"]
    assert metrics["dominant_frequency"] is None
    assert not metrics["angular_reliable"]
    assert metrics["group_rms_error"] is None
    assert metrics["reconstruction_errors"] == [0, 0, 0]
    assert np.isfinite(arrays["fourier_spectrum"]).all()
    points = circle()[:, :2]
    points[0] *= 1e-12
    assert not angular_consistency(points)["angular_reliable"]


def test_cyclic_order_uses_saved_ids(curve, mappings):
    point_to_id, _ = mappings
    reversed_mapping = {point: 18-index for point, index in point_to_id.items()}
    inverse = {index: point for point, index in reversed_mapping.items()}
    generator, order = cyclic_order(curve, reversed_mapping, inverse)
    assert generator == (0, 6)
    assert sorted(order) == list(range(19))
    # (0,6) = 7*(5,1), from the fixed test vector in conftest.
    assert order == [18 - (7*k % 19) for k in range(19)]
    inverse[0] = None
    with pytest.raises(ValueError, match="not inverses"):
        cyclic_order(curve, reversed_mapping, inverse)


def test_selection_uses_observed_accuracy(tmp_path):
    candidates = [{"path": tmp_path / f"checkpoint_epoch_{k}.pt", "epoch": k,
                   "train": 1, "val": v} for k, v in enumerate([0.1, 0.5, 1, 0.2, 0.9, 1, 1, 1], 1)]
    run = {"directory": tmp_path, "config": {"model": "transformer", "adaptive_lr": True,
           "split_mode": "commutative"}, "history": {"val_accuracy": [c["val"] for c in candidates]},
           "candidates": candidates}
    primary, selected = select_checkpoints([run], 7)
    assert primary is run
    assert len(selected) == 7
    assert {1, 2, 3, 5, 8}.issubset({c["epoch"] for c in selected})
