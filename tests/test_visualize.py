import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from visualize import plot_model_comparison, plot_training_history, rolling_average


def test_rolling_average():
    values = [1, 2, 3, 4]
    np.testing.assert_allclose(rolling_average(values, 3), [1, 1.5, 2, 3])
    np.testing.assert_allclose(rolling_average(values), [1, 1.5, 2, 2.5])
    np.testing.assert_allclose(rolling_average([7]), [7])
    assert rolling_average([]).size == 0
    assert values == [1, 2, 3, 4]
    smoothed = rolling_average(np.arange(1, 102))
    assert smoothed[99] == 50.5 and smoothed[100] == 51.5


def test_plot_alignment_and_raw_history(monkeypatch):
    history = {"train_accuracy": [0.2, 0.4], "val_accuracy": [0.1, 0.3],
               "train_loss": [2.0, 1.0], "val_loss": [3.0, 2.0]}
    original = {key: values.copy() for key, values in history.items()}
    monkeypatch.setattr(plt, "show", lambda: None)
    close = plt.close
    monkeypatch.setattr(plt, "close", lambda *args: None)
    try:
        for plot, data in [(plot_training_history, history), (plot_model_comparison, {"tiny": history})]:
            plot(data, "Test")
            for ax in plt.gcf().axes:
                assert ax.get_xscale() == "log"
                for raw, smooth in zip(ax.lines[::2], ax.lines[1::2]):
                    assert raw.get_color() == smooth.get_color()
                    assert raw.get_alpha() < 1
                    assert smooth.get_linewidth() > raw.get_linewidth()
                    np.testing.assert_array_equal(smooth.get_xdata(), [1, 2])
                    np.testing.assert_allclose(smooth.get_ydata(), rolling_average(raw.get_ydata()))
            close(plt.gcf())
        assert history == original
    finally:
        close("all")
