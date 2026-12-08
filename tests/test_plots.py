from ledgergpt.plots import plot_probe_accuracy_by_layer, plot_probe_accuracy_by_model_size

# the numbers below are made-up inputs for checking that the plotting code runs, not results


def test_probe_accuracy_by_layer_writes_a_png(tmp_path):
    out = tmp_path / "layers.png"
    plot_probe_accuracy_by_layer({"toy model": [0.1, 0.2, 0.3]}, out, baseline={"toy baseline": [0.1, 0.1, 0.1]})
    assert out.stat().st_size > 0


def test_probe_accuracy_by_model_size_writes_a_png(tmp_path):
    out = tmp_path / "sizes.png"
    plot_probe_accuracy_by_model_size([1e6, 3e6, 1e7], [0.1, 0.2, 0.3], out, labels=["a", "b", "c"])
    assert out.stat().st_size > 0
