"""Capped classes keep the preferred (real-camera) sources whole."""
import numpy as np
import pytest

pytest.importorskip("torch")
from training.actions.train import select  # noqa: E402


def test_cap_keeps_preferred_sources():
    n_ntu, n_chad = 1000, 50
    label = np.array(["other"] * (n_ntu + n_chad) + ["falling"] * 100)
    source = np.array(["ntu120"] * n_ntu + ["chad"] * n_chad + ["ntu120"] * 100)
    data = {"label": label, "source": source, "split": np.full(len(label), "train"),
            "group": np.array([f"g{i % 200}" for i in range(len(label))])}
    tr, _, _ = select(data, ["other", "falling"], 8000, np.random.default_rng(0), {"other": 200}, ["chad"])
    picked = tr[label[tr] == "other"]
    assert len(picked) <= 200
    # without --prefer, CHAD would be ~5% of the 200 (about 10 windows); with it, all of its training windows stay
    assert (source[picked] == "chad").sum() >= 0.8 * n_chad
