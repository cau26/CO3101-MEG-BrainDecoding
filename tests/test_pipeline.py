# -*- coding: utf-8 -*-
"""Kiem thu don vi cho meg_pipeline.py.  Chay:  python -m pytest -q test_pipeline.py"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
import torch

import meg_pipeline as mp


# ---------------------------------------------------------------- mo hinh
@pytest.mark.parametrize("task,k,expected", [("speech", 64, 259_202), ("phoneme", 64, 283_943),
                                             ("phoneme", 306, 423_335)])
def test_param_count(task, k, expected):
    assert mp.n_params(mp.MEGCNN(task, k=k)) == expected


def test_output_shapes():
    torch.manual_seed(0)
    sp = mp.MEGCNN("speech", k=64).eval()
    ph = mp.MEGCNN("phoneme", k=64, use_instance_norm=True).eval()
    assert sp(torch.randn(3, 306, 625)).shape == (3, 2, 625)
    assert ph(torch.randn(5, 306, 125)).shape == (5, 39)


def test_backward_runs():
    m = mp.MEGCNN("phoneme", k=64)
    loss = torch.nn.functional.cross_entropy(m(torch.randn(4, 306, 125)), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())
    # PCA va thong ke la buffer, khong co gradient
    assert not m.transform.pca_W.requires_grad


def test_identity_transform_without_pca():
    t = mp.InputTransform(k=306)
    x = torch.randn(2, 306, 50)
    assert torch.equal(t.project(t.normalize(x)), x)


def test_instance_norm_statistics():
    x = torch.randn(4, 306, 125) * 3 + 5
    z = mp.instance_norm(x)
    assert torch.allclose(z.mean(-1), torch.zeros(4, 306), atol=1e-4)
    assert torch.allclose(z.std(-1, unbiased=False), torch.ones(4, 306), atol=1e-3)


def test_augment_keeps_shape_and_finite():
    x = torch.randn(64, 306, 125)
    y = mp.augment_batch(x, p=1.0)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert not torch.equal(x, y)


# ---------------------------------------------------------------- PCA
def test_pca_orthonormal_and_captures_structure():
    g = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(306, 306, generator=g))[0][:, :8]       # 8 huong chinh
    z = torch.randn(200 * 50, 8, generator=g) * 5
    x = (z @ basis.T + 0.1 * torch.randn(200 * 50, 306, generator=g)).view(200, 50, 306).permute(0, 2, 1)
    pca = mp.fit_pca([x[i:i + 20] for i in range(0, 200, 20)], k=8, use_instance_norm=False)
    W = pca["W"]
    assert torch.allclose(W @ W.T, torch.eye(8), atol=1e-4)
    assert pca["ratio"] > 0.95
    assert mp.pca_retained([x], pca["mean"], W, False) > 0.95


# ---------------------------------------------------------------- chuan hoa
def test_pool_stats_matches_concatenation():
    rng = np.random.default_rng(0)
    parts = [rng.normal(loc=i, scale=1 + i, size=(306, 1000 * (i + 1))) for i in range(3)]
    stats = [dict(n=p.shape[1], mean=p.mean(1), var=p.var(1)) for p in parts]
    mean, std, zero = mp.pool_stats(stats)
    allx = np.concatenate(parts, 1)
    assert np.allclose(mean, allx.mean(1)) and np.allclose(std, allx.std(1)) and zero == 0


def test_class_weights():
    w = mp.class_weights(np.array([100, 25, 0, 4]))
    assert w[2] == 0
    assert np.isclose(w[[0, 1, 3]].mean(), 1.0)
    assert w[0] < w[1] < w[3]


# ---------------------------------------------------------------- danh gia
def test_f1_macro_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, 5, 500))
    cm = np.zeros((6, 6), dtype=np.int64)        # lop 5 vang mat ca y lan p
    np.add.at(cm, (y, p), 1)
    m = mp.metrics_from_cm(cm, list("abcdef"))
    assert np.isclose(m["f1_macro"], sk.f1_score(y, p, average="macro"))
    assert np.isclose(m["accuracy"], sk.accuracy_score(y, p))
    assert np.isclose(m["balanced_accuracy"], sk.balanced_accuracy_score(y, p))


def test_make_groups():
    labels = np.array([0] * 250 + [1] * 30 + [2] * 100)
    groups, gl = mp.make_groups(labels, 100, np.random.default_rng(0))
    assert groups.shape == (3 + 1 + 1, 100)
    for g, c in zip(groups, gl):
        assert (labels[g] == c).all()
    covered = set(np.concatenate([g for g, c in zip(groups, gl) if c == 0]).tolist())
    assert covered == set(range(250))


def test_boundary_profile():
    y = np.array([[0] * 50 + [1] * 50])
    p = y.copy()
    p[0, 48:52] = 1 - p[0, 48:52]       # sai ngay quanh ranh gioi
    prof = mp.boundary_error_profile(y, p, sfreq=250)
    assert prof[0]["error_rate"] > 0 and prof[1]["error_rate"] == 0


# ---------------------------------------------------------------- nhan tu events.tsv
def test_speech_label_array():
    df = pd.DataFrame(dict(kind=["word", "silence", "word", "phoneme"], segment=["a", "", "b", "ah_B"],
                           timemeg=[1.0, 2.0, 3.0, 1.0], duration=[1.0, 1.0, 1.0, 0.1]))
    lab = mp.speech_label_array(df, sfreq=10)
    assert lab[:10].sum() == 0          # truoc moc dau tien: khoang lang
    assert lab[10:20].all()             # tu dau tien: tieng noi
    assert lab[20:30].sum() == 0        # dong silence
    assert lab[30:40].all()


def test_phoneme_events_filters():
    ph2id = {p: i for i, p in enumerate(mp.FALLBACK_PHONEMES)}
    df = pd.DataFrame(dict(kind=["phoneme"] * 4 + ["word"], segment=["ah_B", "sil", "oov_S", "zh_E", "w"],
                           timemeg=[0.5, 1.0, 1.5, 2.0, 0.5], duration=[0.1] * 5))
    on, y = mp.phoneme_events(df, ph2id)
    assert list(on) == [0.5, 2.0] and list(y) == [ph2id["ah"], ph2id["zh"]]


# ---------------------------------------------------------------- luong du lieu day du
def test_datastore_and_windows_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        keys = [("0", "1", "SynthA", "1"), ("0", "2", "SynthA", "1")]
        mp.make_synthetic_dataset(d, keys, seconds=20)
        stats = [mp.run_stats(mp.h5_path(d, rk)) for rk in keys]
        mean, std, _ = mp.pool_stats(stats)
        store = mp.DataStore(d, keys, mean, std, torch.device("cpu"), dtype=torch.float32)
        # cua so lay tu kho phai trung voi du lieu goc da chuan hoa
        import h5py
        with h5py.File(mp.h5_path(d, keys[1]), "r") as f:
            raw = f["data"][:, 1000:1125]
        ref = np.clip((raw - mean[:, None]) / std[:, None], -mp.CLIP, mp.CLIP)
        win = store.windows(torch.tensor([store.offset(keys[1]) + 1000]), 125)[0].numpy()
        assert np.allclose(win, ref, atol=1e-4)
        # kho giu tren RAM (store_device=cpu) phai cho cung cua so va nhan nhu kho mac dinh
        store_cpu = mp.DataStore(d, keys, mean, std, torch.device("cpu"), dtype=torch.float32,
                                 store_device="cpu")
        st = torch.tensor([store.offset(keys[0]) + 7, store.offset(keys[1]) + 1000])
        assert torch.equal(store_cpu.windows(st, 125), store.windows(st, 125))
        assert store_cpu.store_device.type == "cpu"


def test_pick_store_device_without_cuda():
    cpu = torch.device("cpu")
    assert mp.pick_store_device("auto", cpu, 10 ** 12) == cpu
    assert mp.pick_store_device("cpu", torch.device("cuda"), 1) == cpu


def test_checkpoint_roundtrip(tmp_path):
    m = mp.MEGCNN("phoneme", k=64, use_instance_norm=True).eval()
    m.transform.pca_W.copy_(torch.linalg.qr(torch.randn(306, 64))[0].T)
    torch.save(dict(model=m.state_dict()), tmp_path / "best.pt")
    m2 = mp.MEGCNN("phoneme", k=64, use_instance_norm=True).eval()
    m2.load_state_dict(torch.load(tmp_path / "best.pt")["model"])
    x = torch.randn(2, 306, 125)
    assert torch.allclose(m(x), m2(x))
