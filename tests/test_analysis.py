# -*- coding: utf-8 -*-
"""Kiem thu cho analysis_bootstrap.py: chay bang `python -m pytest -q test_analysis.py`."""
import os

import numpy as np

from analysis_bootstrap import bootstrap_f1, f1_macro_batch, run
from meg_pipeline import metrics_from_cm


def test_f1_batch_matches_pipeline_metric():
    rng = np.random.default_rng(1)
    for C in (2, 39):
        y = rng.integers(0, C, 500)
        p = np.where(rng.random(500) < 0.4, y, rng.integers(0, C, 500))
        cm = np.zeros((C, C), dtype=np.int64)
        np.add.at(cm, (y, p), 1)
        assert abs(f1_macro_batch(cm[None])[0] - metrics_from_cm(cm, [str(i) for i in range(C)])["f1_macro"]) < 1e-12


def test_speech_units_keep_windows_together():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, (40, 25))
    p = np.where(rng.random((40, 25)) < 0.8, y, 1 - y)
    cm = np.zeros((2, 2), dtype=np.int64)
    np.add.at(cm, (y.ravel(), p.ravel()), 1)
    idx = rng.integers(0, 40, (50, 40))
    full, boots = bootstrap_f1(y, p, 2, idx)
    assert abs(full - metrics_from_cm(cm, ["0", "1"])["f1_macro"]) < 1e-12
    assert boots.shape == (50,) and np.all((boots >= 0) & (boots <= 1))


def test_paired_difference_of_identical_models_is_zero(tmp_path):
    rng = np.random.default_rng(3)
    y = rng.integers(0, 39, 300)
    p = np.where(rng.random(300) < 0.3, y, rng.integers(0, 39, 300))
    for exp in ("A1", "A3"):
        d = os.path.join(tmp_path, "phoneme", exp)
        os.makedirs(d)
        np.savez_compressed(os.path.join(d, "test_predictions.npz"), y=y, p=p)
    res = run(str(tmp_path), n_boot=200, seed=0)
    comp = res["comparisons"]["phoneme"][0]
    assert comp["a"] == "A3" and comp["b"] == "A1"
    assert comp["diff"] == 0 and comp["ci95"] == [0.0, 0.0]
