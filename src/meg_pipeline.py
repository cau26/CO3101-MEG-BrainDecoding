# -*- coding: utf-8 -*-
"""
meg_pipeline.py - Brain Decoding from MEG tren LibriBrain 2025.

Do an tong hop huong Tri tue nhan tao (CO3101) - Nhom 1 - HK261.

Hai bai toan:
  * speech  : phat hien tieng noi / khoang lang tai tung diem thoi gian
              (cua so 2,5 s = 625 diem, 2 lop).
  * phoneme : phan loai 39 am vi tu cua so 0,5 s (125 diem) tinh tu moc
              bat dau am vi.

Luong xu ly:
  tai du lieu (Hugging Face pnpl/LibriBrain)
  -> chuan hoa global theo thong ke tap train (z-score theo kenh, cat +-10)
  -> giu tin hieu lien tuc cua moi ban ghi tren GPU (float16)
  -> cat cua so theo tung lo
  -> [chuan hoa tung cua so]  (cau hinh "instance")
  -> [tang cuong du lieu]     (chi khi train, cau hinh A5)
  -> PCA co dinh 306 -> K     (hoc tu tap train, khong cap nhat bang gradient)
  -> CNN 1D 4 khoi -> logits.

Cac cau hinh thi nghiem (Bang 8 trong bao cao tuan 7):
  A0   : luon doan lop pho bien nhat cua train (khong huan luyen)
  A1   : global + PCA 64 + CNN                 (mo hinh co so)
  A2   : global + 306 kenh (khong PCA) + CNN
  A3   : instance + PCA 64 + CNN
  A4   : A3 + trong so lop 1/sqrt(n_c)
  A5   : A4 + tang cuong du lieu
  G100 : A3, nhung moi mau la trung binh 100 cua so cung nhan (chi phoneme)

Lenh:
  python meg_pipeline.py download --data DATA --train-runs 30
  python meg_pipeline.py run-all  --data DATA --out OUT --train-runs 30
  python meg_pipeline.py summary  --out OUT
  python meg_pipeline.py selftest   # chay thu toan bo luong voi du lieu gia lap
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Hang so
# ---------------------------------------------------------------------------

N_CH = 306                      # so cam bien MEG (MEGIN/Elekta)
PREPROC = "bads+headpos+sss+notch+bp+ds"
HF_REPOS = ["pnpl/LibriBrain", "pnpl/LibriBrain-Competition-2025"]
CLIP = 10.0                     # cat gia tri sau z-score (mac dinh cua pnpl)
SEED = 42

TASKS = {
    "speech": dict(T=625, n_classes=2, batch=32, lr=1e-3),
    "phoneme": dict(T=125, n_classes=39, batch=256, lr=1e-3),
}

EXPERIMENTS = {
    "A1": dict(norm="global", k=64, class_weight=False, augment=False, group=1),
    "A2": dict(norm="global", k=N_CH, class_weight=False, augment=False, group=1),
    "A3": dict(norm="instance", k=64, class_weight=False, augment=False, group=1),
    "A4": dict(norm="instance", k=64, class_weight=True, augment=False, group=1),
    "A5": dict(norm="instance", k=64, class_weight=True, augment=True, group=1),
    "G100": dict(norm="instance", k=64, class_weight=False, augment=False, group=100),
}

DEFAULT_ORDER = {
    "speech": ["A1", "A3", "A4", "A2", "A5"],
    "phoneme": ["A1", "A3", "A4", "G100", "A2", "A5"],
}

# Gia tri du phong, giong pnpl 0.2.0 (DEFAULT_CONSTANTS) khi khong import duoc pnpl.
_FALLBACK_SESSIONS = {
    "Sherlock1": list(range(1, 11)),
    "Sherlock2": list(range(1, 13)),
    "Sherlock3": list(range(1, 13)),
    "Sherlock4": [1, 3, 4, 5, 6, 7, 8, 10, 11, 12],
    "Sherlock5": list(range(1, 16)),
    "Sherlock6": [1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13],
    "Sherlock7": list(range(1, 15)),
}
FALLBACK_RUN_KEYS = []
for _task, _sessions in _FALLBACK_SESSIONS.items():
    for _ses in _sessions:
        FALLBACK_RUN_KEYS.append(("0", str(_ses), _task, "1"))
    if _task == "Sherlock1":
        FALLBACK_RUN_KEYS += [("0", "11", "Sherlock1", "2"), ("0", "12", "Sherlock1", "2")]
FALLBACK_VAL = [("0", "11", "Sherlock1", "2")]
FALLBACK_TEST = [("0", "12", "Sherlock1", "2")]
FALLBACK_PHONEMES = [
    "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh", "er", "ey",
    "f", "g", "hh", "ih", "iy", "jh", "k", "l", "m", "n", "ng", "ow", "oy", "p",
    "r", "s", "sh", "t", "th", "uh", "uw", "v", "w", "y", "z", "zh",
]


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def load_constants() -> dict:
    """Lay danh sach ban ghi va bang am vi tu pnpl (neu co), neu khong thi dung ban du phong."""
    try:
        from pnpl.datasets.libribrain2025 import constants as C  # type: ignore

        return dict(
            run_keys=[tuple(map(str, k)) for k in C.RUN_KEYS],
            val=[tuple(map(str, k)) for k in C.VALIDATION_RUN_KEYS],
            test=[tuple(map(str, k)) for k in C.TEST_RUN_KEYS],
            phonemes=list(C.PHONEME_LABELS_SORTED),
            source="pnpl",
        )
    except Exception:
        return dict(run_keys=FALLBACK_RUN_KEYS, val=FALLBACK_VAL, test=FALLBACK_TEST,
                    phonemes=FALLBACK_PHONEMES, source="fallback")


def make_splits(n_train: int, consts: dict, splits_file: str | None = None) -> dict:
    """Chia theo ban ghi: validation = Sherlock1 ses-11, test = Sherlock1 ses-12 (chuan PNPL 2025)."""
    if splits_file:
        with open(splits_file) as f:
            raw = json.load(f)
        return {k: [tuple(map(str, rk)) for rk in v] for k, v in raw.items()}
    val, test = consts["val"], consts["test"]
    train_all = [rk for rk in consts["run_keys"] if rk not in val and rk not in test]
    train = train_all if n_train <= 0 else train_all[:n_train]
    splits = {"train": train, "validation": list(val), "test": list(test)}
    seen = set()
    for name, keys in splits.items():
        for rk in keys:
            if rk in seen:
                raise ValueError(f"Ban ghi {rk} xuat hien o nhieu tap")
            seen.add(rk)
    return splits


def h5_path(data: str, rk: tuple) -> str:
    s, ses, task, run = rk
    return os.path.join(data, task, "derivatives", "serialised",
                        f"sub-{s}_ses-{ses}_task-{task}_run-{run}_proc-{PREPROC}_meg.h5")


def tsv_path(data: str, rk: tuple) -> str:
    s, ses, task, run = rk
    return os.path.join(data, task, "derivatives", "events",
                        f"sub-{s}_ses-{ses}_task-{task}_run-{run}_events.tsv")


def rk_name(rk: tuple) -> str:
    return "-".join(rk)


# ---------------------------------------------------------------------------
# Tai du lieu
# ---------------------------------------------------------------------------

def download(data: str, run_keys: list, workers: int = 4) -> None:
    from huggingface_hub import hf_hub_download

    paths = [p for rk in run_keys for p in (h5_path(data, rk), tsv_path(data, rk))]
    todo = [p for p in paths if not os.path.exists(p)]
    log(f"Can tai {len(todo)}/{len(paths)} tep vao {data}")
    if not todo:
        return

    def fetch(path: str) -> str:
        rel = os.path.relpath(path, data).replace(os.sep, "/")
        last = None
        for repo in HF_REPOS:
            for attempt in range(4):
                try:
                    hf_hub_download(repo_id=repo, repo_type="dataset", filename=rel, local_dir=data)
                    return path
                except Exception as e:  # noqa: BLE001
                    last = e
                    if type(e).__name__ in ("EntryNotFoundError", "RepositoryNotFoundError",
                                            "GatedRepoError"):
                        break
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"Khong tai duoc {rel}: {last}")

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, p in enumerate(ex.map(fetch, todo), 1):
            if i % 4 == 0 or i == len(todo):
                log(f"  da tai {i}/{len(todo)} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------------------
# Nhan tu tep events.tsv (cung quy tac voi pnpl 0.2.0)
# ---------------------------------------------------------------------------

def _start_end(rows: pd.DataFrame, sfreq: float):
    t = pd.to_numeric(rows["timemeg"], errors="coerce")
    d = pd.to_numeric(rows["duration"], errors="coerce")
    ok = t.notna() & d.notna()
    start = (t[ok] * sfreq).astype(int).to_numpy()
    dur = (d[ok] * sfreq).astype(int).to_numpy()
    return start, start + dur


def speech_label_array(df: pd.DataFrame, sfreq: float):
    """Mang nhan 0/1 theo tung mau. Mac dinh la tieng noi, cac dong 'silence' la khoang lang,
    doan truoc moc chu thich dau tien la khoang lang."""
    words = df[df["kind"] == "word"]
    sil = df[df["kind"] == "silence"]
    if words.empty:
        return None
    ws, we = _start_end(words, sfreq)
    if sil.empty:
        lab = np.zeros(int(we.max()) + 1, dtype=np.int8)
        for s, e in zip(ws, we):
            lab[s:e] = 1
        return lab
    ss, se = _start_end(sil, sfreq)
    lab = np.ones(int(max(we.max(), se.max())) + 1, dtype=np.int8)
    lab[: max(int(min(ws.min(), ss.min())), 0)] = 0
    for s, e in zip(ss, se):
        lab[s:e] = 0
    return lab


def phoneme_events(df: pd.DataFrame, ph2id: dict):
    """Moc bat dau (giay) va nhan cua cac am vi hop le (bo 'sil', 'oov_S')."""
    p = df[df["kind"] == "phoneme"]
    p = p[(p["segment"] != "oov_S") & (p["segment"] != "sil")]
    base = p["segment"].astype(str).str.split("_").str[0]
    keep = base.isin(list(ph2id))
    onsets = pd.to_numeric(p.loc[keep, "timemeg"], errors="coerce").to_numpy(dtype=np.float64)
    labels = base[keep].map(ph2id).to_numpy()
    ok = ~np.isnan(onsets)
    return onsets[ok], labels[ok].astype(np.int64)


# ---------------------------------------------------------------------------
# Thong ke, kiem tra chat luong va kho du lieu tren GPU
# ---------------------------------------------------------------------------

def run_stats(path: str, chunk: int = 60000) -> dict:
    """Mean/var tung kenh tren toan bo ban ghi + kiem tra NaN/Inf (doc theo khoi de tiet kiem RAM)."""
    with h5py.File(path, "r") as f:
        d = f["data"]
        n_ch, n = d.shape
        sfreq = float(f.attrs["sample_frequency"])
        s1 = np.zeros(n_ch)
        s2 = np.zeros(n_ch)
        bad = 0
        for i in range(0, n, chunk):
            x = d[:, i:i + chunk].astype(np.float64)
            fin = np.isfinite(x)
            bad += int((~fin).sum())
            x[~fin] = 0.0
            s1 += x.sum(1)
            s2 += (x * x).sum(1)
    mean = s1 / n
    var = np.maximum(s2 / n - mean ** 2, 0.0)
    return dict(n=int(n), n_ch=int(n_ch), sfreq=sfreq, mean=mean, var=var, nonfinite=bad)


def pool_stats(stats: list) -> tuple:
    n = np.array([s["n"] for s in stats], dtype=np.float64)
    means = np.stack([s["mean"] for s in stats])
    vars_ = np.stack([s["var"] for s in stats])
    mean = (means * n[:, None]).sum(0) / n.sum()
    var = ((vars_ + (means - mean) ** 2) * n[:, None]).sum(0) / n.sum()
    std = np.sqrt(var)
    zero = int((std == 0).sum())
    std[std == 0] = 1.0
    return mean, std, zero


class DataStore:
    """Tin hieu da chuan hoa global cua nhieu ban ghi, noi lien nhau theo truc thoi gian.

    `device` la thiet bi tinh toan (cac lo tra ve nam tren do). `store_device` la noi giu du lieu:
    mac dinh trung voi `device`; dat "cpu" khi GPU khong du bo nho (vd. GPU 8 GB) - du lieu nam
    tren RAM, moi lo duoc cat tren CPU roi chuyen len GPU."""

    def __init__(self, data: str, run_keys: list, mean: np.ndarray, std: np.ndarray,
                 device: torch.device, dtype=torch.float16, chunk: int = 60000,
                 store_device: torch.device | None = None):
        self.keys = list(run_keys)
        self.lengths = []
        for rk in self.keys:
            with h5py.File(h5_path(data, rk), "r") as f:
                self.lengths.append(int(f["data"].shape[1]))
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)[:-1]]).astype(np.int64)
        total = int(sum(self.lengths))
        self.device = device
        self.store_device = torch.device(store_device) if store_device is not None else device
        sd = self.store_device
        self.X = torch.empty((N_CH, total), dtype=dtype, device=sd)
        self.S = torch.full((total,), -1, dtype=torch.int8, device=sd)
        mean32 = mean.astype(np.float32)[:, None]
        std32 = std.astype(np.float32)[:, None]
        for rk, off, n in zip(self.keys, self.offsets, self.lengths):
            with h5py.File(h5_path(data, rk), "r") as f:
                d = f["data"]
                for i in range(0, n, chunk):
                    x = d[:, i:i + chunk].astype(np.float32)
                    x = (x - mean32) / std32
                    np.nan_to_num(x, copy=False, nan=0.0, posinf=CLIP, neginf=-CLIP)
                    np.clip(x, -CLIP, CLIP, out=x)
                    self.X[:, off + i: off + i + x.shape[1]] = torch.from_numpy(x).to(device=sd, dtype=dtype)
        self._ar = torch.arange(max(t["T"] for t in TASKS.values()), device=sd)

    def offset(self, rk: tuple) -> int:
        return int(self.offsets[self.keys.index(rk)])

    def length(self, rk: tuple) -> int:
        return self.lengths[self.keys.index(rk)]

    def set_speech_labels(self, rk: tuple, lab: np.ndarray) -> int:
        off, n = self.offset(rk), self.length(rk)
        usable = min(len(lab), n)
        self.S[off:off + usable] = torch.from_numpy(lab[:usable].astype(np.int8)).to(self.store_device)
        return usable

    def _index(self, starts: torch.Tensor, T: int) -> torch.Tensor:
        starts = starts.to(self.store_device)
        return (starts[:, None] + self._ar[:T][None, :]).reshape(-1)

    def windows(self, starts: torch.Tensor, T: int) -> torch.Tensor:
        """(B,) chi so bat dau -> (B, 306, T) float32 tren `device`."""
        idx = self._index(starts, T)
        x = self.X.index_select(1, idx).view(N_CH, starts.numel(), T)
        x = x.to(self.device, non_blocking=True)
        return x.permute(1, 0, 2).float().contiguous()

    def speech_labels(self, starts: torch.Tensor, T: int) -> torch.Tensor:
        lab = self.S.index_select(0, self._index(starts, T)).view(starts.numel(), T)
        return lab.to(self.device, non_blocking=True).long()

    @property
    def gpu_bytes(self) -> int:
        return self.X.element_size() * self.X.numel() + self.S.numel()


@dataclass
class Split:
    name: str
    task: str
    starts: torch.Tensor          # chi so bat dau (toan cuc trong DataStore)
    labels: torch.Tensor | None   # nhan am vi (phoneme), None voi speech

    def __len__(self) -> int:
        return int(self.starts.numel())


def build_split(data: str, store: DataStore, keys: list, task: str, ph2id: dict, sfreq: float,
                speech_cache: dict) -> Split:
    T = TASKS[task]["T"]
    starts, labels = [], []
    for rk in keys:
        off, n = store.offset(rk), store.length(rk)
        if task == "speech":
            usable = speech_cache[rk]
            st = np.arange(0, usable - T, T, dtype=np.int64)   # cua so khong chong lan (giong pnpl)
            starts.append(st + off)
        else:
            df = pd.read_csv(tsv_path(data, rk), sep="\t")
            on, y = phoneme_events(df, ph2id)
            st = np.floor(on * sfreq).astype(np.int64)
            ok = (st >= 0) & (st + T <= n)
            starts.append(st[ok] + off)
            labels.append(y[ok])
    dev = store.device
    st = torch.from_numpy(np.concatenate(starts)).to(dev)
    lab = torch.from_numpy(np.concatenate(labels)).to(dev) if labels else None
    return Split(name="", task=task, starts=st, labels=lab)


# ---------------------------------------------------------------------------
# Mo hinh
# ---------------------------------------------------------------------------

def instance_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    m = x.mean(-1, keepdim=True)
    v = x.var(-1, unbiased=False, keepdim=True)
    return (x - m) / torch.sqrt(v + eps)


class InputTransform(nn.Module):
    """Chuan hoa tung cua so (tuy chon) + PCA co dinh. Cac tham so la buffer, khong hoc bang gradient."""

    def __init__(self, k: int = 64, use_instance_norm: bool = False, n_ch: int = N_CH):
        super().__init__()
        self.k = k
        self.use_instance_norm = use_instance_norm
        self.register_buffer("pca_mean", torch.zeros(n_ch))
        self.register_buffer("pca_W", torch.eye(n_ch)[:k].clone())

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return instance_norm(x) if self.use_instance_norm else x

    def project(self, x: torch.Tensor) -> torch.Tensor:
        if self.k >= x.shape[1]:
            return x
        return torch.einsum("kc,bct->bkt", self.pca_W, x - self.pca_mean[None, :, None])


class MEGCNN(nn.Module):
    """CNN 1D 4 khoi (Conv1d - GroupNorm(8) - ReLU - Dropout), do gian 1/2/4/8, giu nguyen truc thoi gian."""

    BLOCKS = [(64, 9, 1), (128, 7, 2), (128, 5, 4), (128, 5, 8)]

    def __init__(self, task: str, k: int = 64, use_instance_norm: bool = False,
                 n_classes: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.task = task
        self.transform = InputTransform(k, use_instance_norm)
        layers, cin = [], min(k, N_CH)
        for cout, ks, dil in self.BLOCKS:
            layers += [nn.Conv1d(cin, cout, ks, padding=dil * (ks - 1) // 2, dilation=dil, bias=False),
                       nn.GroupNorm(8, cout), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            cin = cout
        self.features = nn.Sequential(*layers)
        n_classes = n_classes or TASKS[task]["n_classes"]
        if task == "speech":
            self.head = nn.Conv1d(128, n_classes, 1)                 # logits B x 2 x T
        else:
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(5), nn.Flatten(),
                                      nn.Linear(128 * 5, n_classes))  # logits B x 39

    def forward(self, x: torch.Tensor, augment=None) -> torch.Tensor:
        x = self.transform.normalize(x)
        if augment is not None and self.training:
            x = augment(x)
        x = self.transform.project(x)
        return self.head(self.features(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def augment_batch(x: torch.Tensor, p: float = 0.3, scale=(0.9, 1.1), noise: float = 0.03,
                  chan_p: float = 0.02) -> torch.Tensor:
    """Thay doi bien do, cong nhieu Gaussian, che cam bien; moi phep bat voi xac suat p cho tung cua so."""
    B, C, _ = x.shape
    dev = x.device
    m = (torch.rand(B, 1, 1, device=dev) < p).float()
    s = torch.empty(B, 1, 1, device=dev).uniform_(*scale)
    x = x * (1 + m * (s - 1))
    m = (torch.rand(B, 1, 1, device=dev) < p).float()
    x = x + m * noise * torch.randn_like(x)
    m = torch.rand(B, 1, 1, device=dev) < p
    drop = (torch.rand(B, C, 1, device=dev) < chan_p) & m
    return x.masked_fill(drop, 0.0)


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

@torch.no_grad()
def fit_pca(batches, k: int, use_instance_norm: bool) -> dict:
    """PCA theo chieu cam bien: moi diem thoi gian la 1 vec-to 306 chieu. Tra ve mean, W (K x 306), ti le phuong sai."""
    s1 = s2 = None
    n = 0
    for x in batches:
        if use_instance_norm:
            x = instance_norm(x)
        z = x.permute(0, 2, 1).reshape(-1, x.shape[1])
        if s1 is None:
            s1 = torch.zeros(z.shape[1], dtype=torch.float64, device=z.device)
            s2 = torch.zeros(z.shape[1], z.shape[1], dtype=torch.float64, device=z.device)
        s1 += z.sum(0).double()
        s2 += (z.T @ z).double()
        n += z.shape[0]
    mean = s1 / n
    cov = s2 / n - torch.outer(mean, mean)
    evals, evecs = torch.linalg.eigh(cov)
    order = torch.argsort(evals, descending=True)
    evals, evecs = evals[order].clamp_min(0), evecs[:, order]
    return dict(mean=mean.float(), W=evecs[:, :k].T.contiguous().float(),
                ratio=float(evals[:k].sum() / evals.sum()), n_points=int(n),
                evals=evals.cpu().numpy())


@torch.no_grad()
def pca_retained(batches, mean: torch.Tensor, W: torch.Tensor, use_instance_norm: bool) -> float:
    tot = kept = 0.0
    for x in batches:
        if use_instance_norm:
            x = instance_norm(x)
        z = x.permute(0, 2, 1).reshape(-1, x.shape[1]) - mean
        tot += float((z * z).sum())
        kept += float(((z @ W.T) ** 2).sum())
    return kept / tot


# ---------------------------------------------------------------------------
# Danh gia
# ---------------------------------------------------------------------------

def metrics_from_cm(cm: np.ndarray, class_names: list) -> dict:
    """F1-macro tinh tren cac lop co mat trong nhan dung hoac du doan (giong sklearn)."""
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    support = cm.sum(1)
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    present = (support > 0) | (cm.sum(0) > 0)
    return dict(
        f1_macro=float(f1[present].mean()) if present.any() else 0.0,
        accuracy=float(tp.sum() / max(cm.sum(), 1)),
        balanced_accuracy=float(rec[support > 0].mean()) if (support > 0).any() else 0.0,
        n=int(cm.sum()),
        per_class={c: dict(precision=float(prec[i]), recall=float(rec[i]), f1=float(f1[i]),
                           support=int(support[i])) for i, c in enumerate(class_names)},
        confusion=cm.astype(np.int64).tolist(),
    )


def boundary_error_profile(y: np.ndarray, p: np.ndarray, sfreq: float) -> list:
    """Ti le loi speech theo khoang cach toi ranh gioi speech/silence gan nhat (trong cung cua so)."""
    bins = [(0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 99.0)]
    errs = np.zeros(len(bins))
    cnt = np.zeros(len(bins))
    T = y.shape[1]
    pos = np.arange(T)
    for yy, pp in zip(y, p):
        ch = np.flatnonzero(np.diff(yy) != 0)
        if ch.size == 0:
            dist = np.full(T, np.inf)
        else:
            b = ch + 0.5
            dist = np.abs(pos[:, None] - b[None, :]).min(1)
        dist_s = dist / sfreq
        wrong = yy != pp
        for i, (lo, hi) in enumerate(bins):
            m = (dist_s >= lo) & (dist_s < hi)
            errs[i] += wrong[m].sum()
            cnt[i] += m.sum()
    return [dict(range_s=[lo, hi], error_rate=float(e / c) if c else None, n=int(c))
            for (lo, hi), e, c in zip(bins, errs, cnt)]


@torch.no_grad()
def evaluate(model: MEGCNN, store: DataStore, split: Split, task: str, batch: int,
             class_names: list, group_cache=None, keep_preds: bool = False, amp: bool = True) -> dict:
    model.eval()
    C = len(class_names)
    T = TASKS[task]["T"]
    dev = store.device
    cm = torch.zeros(C * C, dtype=torch.long, device=dev)
    preds, trues, probs = [], [], []
    use_amp = amp and dev.type == "cuda"
    if group_cache is not None:
        X, Y = group_cache["x"], group_cache["y"]
        for i in range(0, len(Y), batch):
            x = X[i:i + batch].float()
            y = Y[i:i + batch]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            pr = logits.float().argmax(1)
            cm += torch.bincount(y * C + pr, minlength=C * C)
            if keep_preds:
                preds.append(pr.cpu()); trues.append(y.cpu())
                probs.append(torch.softmax(logits.float(), 1).half().cpu())
    else:
        for i in range(0, len(split), batch):
            st = split.starts[i:i + batch]
            x = store.windows(st, T)
            y = store.speech_labels(st, T) if task == "speech" else split.labels[i:i + batch]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            pr = logits.float().argmax(1)
            cm += torch.bincount((y * C + pr).reshape(-1), minlength=C * C)
            if keep_preds:
                preds.append(pr.to(torch.int8 if task == "speech" else torch.int16).cpu())
                trues.append(y.to(torch.int8 if task == "speech" else torch.int16).cpu())
                if task == "phoneme":
                    probs.append(torch.softmax(logits.float(), 1).half().cpu())
    res = metrics_from_cm(cm.view(C, C).cpu().numpy(), class_names)
    if keep_preds:
        res["_y"] = torch.cat(trues).numpy()
        res["_p"] = torch.cat(preds).numpy()
        if probs:
            res["_prob"] = torch.cat(probs).numpy()
    return res


def topk_accuracy(prob: np.ndarray, y: np.ndarray, k: int) -> float:
    top = np.argsort(-prob.astype(np.float32), axis=1)[:, :k]
    return float((top == y[:, None]).any(1).mean())


# ---------------------------------------------------------------------------
# Gom nhom 100 cua so (G100)
# ---------------------------------------------------------------------------

def make_groups(labels: np.ndarray, G: int, rng: np.random.Generator):
    """Chia cua so moi lop thanh nhom G mau; nhom cuoi thieu mau duoc bo sung bang lay mau co hoan lai."""
    groups, glabels = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        for g in range(math.ceil(len(idx) / G)):
            chunk = idx[g * G:(g + 1) * G]
            if len(chunk) < G:
                chunk = np.concatenate([chunk, rng.choice(idx, G - len(chunk), replace=True)])
            groups.append(chunk)
            glabels.append(c)
    order = rng.permutation(len(groups))
    return np.stack(groups)[order], np.asarray(glabels, dtype=np.int64)[order]


@torch.no_grad()
def group_average(store: DataStore, split: Split, groups: np.ndarray, T: int) -> torch.Tensor:
    g = torch.from_numpy(groups).to(store.device)
    st = split.starts[g.reshape(-1)]
    x = store.windows(st, T).view(g.shape[0], g.shape[1], N_CH, T)
    return x.mean(1)


@torch.no_grad()
def grouped_eval_cache(store: DataStore, split: Split, G: int, reps: int, seed: int, T: int,
                       bg: int = 16) -> dict:
    lab = split.labels.cpu().numpy()
    xs, ys, rid = [], [], []
    for r in range(reps):
        groups, gl = make_groups(lab, G, np.random.default_rng(seed + r))
        for i in range(0, len(groups), bg):
            xs.append(group_average(store, split, groups[i:i + bg], T).half())
        ys.append(torch.from_numpy(gl))
        rid.append(torch.full((len(gl),), r, dtype=torch.long))
    return dict(x=torch.cat(xs), y=torch.cat(ys).to(store.device), rep=torch.cat(rid))


# ---------------------------------------------------------------------------
# Huan luyen mot cau hinh
# ---------------------------------------------------------------------------

def class_weights(counts: np.ndarray) -> np.ndarray:
    """w_c = M * a_c / sum(a_j), a_c = 1/sqrt(n_c); lop vang mat nhan trong so 0."""
    counts = np.asarray(counts, dtype=np.float64)
    present = counts > 0
    a = np.where(present, 1.0 / np.sqrt(np.maximum(counts, 1)), 0.0)
    return a * present.sum() / a[present].sum()


def label_counts(store: DataStore, split: Split, task: str) -> np.ndarray:
    C = TASKS[task]["n_classes"]
    if task == "phoneme":
        return torch.bincount(split.labels, minlength=C).cpu().numpy()
    T = TASKS[task]["T"]
    tot = torch.zeros(C, dtype=torch.long, device=store.device)
    for i in range(0, len(split), 512):
        y = store.speech_labels(split.starts[i:i + 512], T)
        tot += torch.bincount(y.reshape(-1), minlength=C)
    return tot.cpu().numpy()


def iterate_windows(store: DataStore, split: Split, T: int, n_max: int, batch: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(len(split), generator=g)[:n_max].to(store.device)
    for i in range(0, idx.numel(), batch):
        yield store.windows(split.starts[idx[i:i + batch]], T)


def save_json(obj, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def train_experiment(task: str, exp: str, store: DataStore, splits: dict, class_names: list,
                     out_dir: str, args) -> dict:
    cfg = EXPERIMENTS[exp]
    tcfg = TASKS[task]
    T, dev = tcfg["T"], store.device
    G = cfg["group"]
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    amp = dev.type == "cuda"
    tr, va, te = splits["train"], splits["validation"], splits["test"]
    batch = args.group_batch if G > 1 else tcfg["batch"]
    max_epochs = args.max_epochs_group if G > 1 else args.max_epochs
    patience = args.patience_group if G > 1 else args.patience

    model = MEGCNN(task, k=cfg["k"], use_instance_norm=cfg["norm"] == "instance",
                   n_classes=len(class_names)).to(dev)
    info = dict(task=task, exp=exp, config=cfg, T=T, batch=batch, lr=tcfg["lr"],
                weight_decay=1e-4, max_epochs=max_epochs, patience=patience,
                n_params=n_params(model), n_train_windows=len(tr), n_val_windows=len(va),
                n_test_windows=len(te), seed=SEED)
    log(f"[{task}/{exp}] {cfg} | tham so hoc: {info['n_params']:,} | cua so train/val/test: "
        f"{len(tr):,}/{len(va):,}/{len(te):,}")

    # --- Cache danh gia (G100) va PCA ---
    val_cache = test_cache = None
    if G > 1:
        val_cache = grouped_eval_cache(store, va, G, args.eval_reps, SEED + 1000, T)
        test_cache = grouped_eval_cache(store, te, G, args.eval_reps, SEED + 2000, T)
        info["n_val_groups"], info["n_test_groups"] = len(val_cache["y"]), len(test_cache["y"])

    if cfg["k"] < N_CH:
        t0 = time.time()
        if G > 1:
            g0, _ = make_groups(tr.labels.cpu().numpy(), G, np.random.default_rng(SEED))
            g0 = g0[: args.pca_windows // 8]

            def tr_batches():
                for i in range(0, len(g0), 16):
                    yield group_average(store, tr, g0[i:i + 16], T)

            def va_batches():
                for i in range(0, min(len(val_cache["y"]), 512), 64):
                    yield val_cache["x"][i:i + 64].float()
        else:
            def tr_batches():
                return iterate_windows(store, tr, T, args.pca_windows, 64, SEED)

            def va_batches():
                return iterate_windows(store, va, T, args.pca_windows, 64, SEED + 1)
        pca = fit_pca(tr_batches(), cfg["k"], cfg["norm"] == "instance")
        model.transform.pca_mean.copy_(pca["mean"])
        model.transform.pca_W.copy_(pca["W"])
        info["pca"] = dict(k=cfg["k"], train_variance_ratio=pca["ratio"], n_points=pca["n_points"],
                           val_variance_ratio=pca_retained(va_batches(), pca["mean"], pca["W"],
                                                           cfg["norm"] == "instance"),
                           top_eigenvalues=pca["evals"][:10].tolist(), fit_seconds=time.time() - t0)
        log(f"[{task}/{exp}] PCA 306->{cfg['k']}: giu {100 * info['pca']['train_variance_ratio']:.2f}% "
            f"phuong sai (train), {100 * info['pca']['val_variance_ratio']:.2f}% (validation)")

    counts = label_counts(store, tr, task)
    info["train_label_counts"] = counts.tolist()
    weight = None
    if cfg["class_weight"]:
        w = class_weights(counts)
        info["class_weights"] = w.tolist()
        weight = torch.tensor(w, dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2,
                                                       min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    aug = augment_batch if cfg["augment"] else None

    history, best, stale, best_epoch = [], -1.0, 0, -1
    ckpt = os.path.join(out_dir, "best.pt")
    t_start = time.time()
    for epoch in range(max_epochs):
        model.train()
        t0 = time.time()
        if G > 1:
            groups, gl = make_groups(tr.labels.cpu().numpy(), G, np.random.default_rng(SEED + epoch))
            n_items = len(groups)
        else:
            perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(SEED + epoch)).to(dev)
            n_items = len(tr)
        tot_loss, n_batches = 0.0, 0
        for i in range(0, n_items, batch):
            if G > 1:
                x = group_average(store, tr, groups[i:i + batch], T)
                y = torch.from_numpy(gl[i:i + batch]).to(dev)
            else:
                sel = perm[i:i + batch]
                st = tr.starts[sel]
                x = store.windows(st, T)
                y = store.speech_labels(st, T) if task == "speech" else tr.labels[sel]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logits = model(x, augment=aug)
                loss = loss_fn(logits.float(), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss khong huu han o epoch {epoch}, lo {n_batches}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss)
            n_batches += 1
            if args.max_batches and n_batches >= args.max_batches:
                break
        train_time = time.time() - t0
        val = evaluate(model, store, va, task, args.eval_batch if G == 1 else 64, class_names,
                       group_cache=val_cache, amp=amp)
        f1 = val["f1_macro"]
        sched.step(f1)
        lr = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=tot_loss / max(n_batches, 1), val_f1_macro=f1,
                            val_accuracy=val["accuracy"], val_balanced_accuracy=val["balanced_accuracy"],
                            lr=lr, epoch_seconds=train_time, eval_seconds=time.time() - t0 - train_time))
        improved = f1 > best + 1e-4
        if improved:
            best, best_epoch, stale = f1, epoch, 0
            torch.save(dict(model=model.state_dict(), task=task, exp=exp, config=cfg,
                            class_names=class_names, epoch=epoch, val_f1_macro=f1), ckpt)
            save_json(strip_private(val) | dict(epoch=epoch), os.path.join(out_dir, "val_best.json"))
        else:
            stale += 1
        log(f"[{task}/{exp}] epoch {epoch:02d} loss {history[-1]['train_loss']:.4f} | val F1 {f1:.4f} "
            f"acc {val['accuracy']:.4f} | lr {lr:.1e} | {train_time:.0f}s{' *' if improved else ''}")
        save_json(history, os.path.join(out_dir, "history.json"))
        if stale >= patience:
            log(f"[{task}/{exp}] dung som sau {patience} epoch khong cai thien")
            break

    info["train_seconds"] = time.time() - t_start
    info["epochs_run"] = len(history)
    info["best_epoch"] = best_epoch
    info["best_val_f1_macro"] = best

    # --- Danh gia test mot lan voi mo hinh tot nhat theo validation ---
    state = torch.load(ckpt, map_location=dev, weights_only=False)
    model.load_state_dict(state["model"])
    test = evaluate(model, store, te, task, args.eval_batch if G == 1 else 64, class_names,
                    group_cache=test_cache, keep_preds=True, amp=amp)
    y, p = test.pop("_y"), test.pop("_p")
    prob = test.pop("_prob", None)
    if task == "speech":
        test["boundary_profile"] = boundary_error_profile(y, p, 250.0)
    else:
        if prob is not None:
            test["top5_accuracy"] = topk_accuracy(prob, y.astype(np.int64), 5)
            test["top10_accuracy"] = topk_accuracy(prob, y.astype(np.int64), 10)
        if G > 1:
            reps = test_cache["rep"].numpy()
            per_rep = []
            for r in np.unique(reps):
                m = reps == r
                cm_r = np.zeros((len(class_names),) * 2, dtype=np.int64)
                np.add.at(cm_r, (y[m].astype(np.int64), p[m].astype(np.int64)), 1)
                per_rep.append(metrics_from_cm(cm_r, class_names)["f1_macro"])
            test["f1_macro_per_rep"] = per_rep
            test["f1_macro_rep_mean"] = float(np.mean(per_rep))
            test["f1_macro_rep_std"] = float(np.std(per_rep))
    np.savez_compressed(os.path.join(out_dir, "test_predictions.npz"), y=y, p=p,
                        **({"prob": prob} if prob is not None else {}))
    save_json(test, os.path.join(out_dir, "test.json"))
    save_json(info, os.path.join(out_dir, "info.json"))
    log(f"[{task}/{exp}] TEST F1-macro {test['f1_macro']:.4f} | acc {test['accuracy']:.4f} | "
        f"bal-acc {test['balanced_accuracy']:.4f} | best epoch {best_epoch} | "
        f"{info['train_seconds'] / 60:.1f} phut")
    return dict(info=info, test=test)


def baseline_experiment(task: str, store: DataStore, splits: dict, class_names: list,
                        out_dir: str) -> dict:
    """A0: luon doan lop pho bien nhat cua train; kem muc tham chieu 'doan ngau nhien theo tan suat'."""
    os.makedirs(out_dir, exist_ok=True)
    C = len(class_names)
    counts = label_counts(store, splits["train"], task)
    major = int(np.argmax(counts))
    prior = counts / counts.sum()
    res = {}
    for name in ("validation", "test"):
        sp_counts = label_counts(store, splits[name], task)
        cm = np.zeros((C, C), dtype=np.int64)
        cm[:, major] = sp_counts
        m = metrics_from_cm(cm, class_names)
        exp_cm = sp_counts[:, None].astype(np.float64) * prior[None, :]
        r = metrics_from_cm(exp_cm, class_names)
        res[name] = dict(majority=strip_private(m) | dict(class_index=major, class_name=class_names[major]),
                         prior_random_expected=dict(f1_macro=r["f1_macro"], accuracy=r["accuracy"],
                                                    balanced_accuracy=r["balanced_accuracy"]))
    test = res["test"]["majority"] | dict(prior_random_expected=res["test"]["prior_random_expected"])
    save_json(test, os.path.join(out_dir, "test.json"))
    save_json(res["validation"]["majority"] | dict(prior_random_expected=res["validation"]["prior_random_expected"]),
              os.path.join(out_dir, "val_best.json"))
    save_json(dict(task=task, exp="A0", train_label_counts=counts.tolist(), majority_class=class_names[major]),
              os.path.join(out_dir, "info.json"))
    log(f"[{task}/A0] lop pho bien nhat '{class_names[major]}' -> TEST F1-macro {test['f1_macro']:.4f} "
        f"acc {test['accuracy']:.4f} | ngau nhien theo tan suat: F1 "
        f"{res['test']['prior_random_expected']['f1_macro']:.4f}")
    return res


# ---------------------------------------------------------------------------
# Chuan bi du lieu: thong ke, kho GPU, cua so, bao cao ton kho
# ---------------------------------------------------------------------------

def prepare(args, consts: dict, splits: dict, device: torch.device):
    all_keys = splits["train"] + splits["validation"] + splits["test"]
    missing = [rk for rk in all_keys if not (os.path.exists(h5_path(args.data, rk))
                                             and os.path.exists(tsv_path(args.data, rk)))]
    if missing:
        if args.no_download:
            raise FileNotFoundError(f"Thieu du lieu: {missing}")
        download(args.data, missing)

    # Gioi han bo nho thiet bi: bot ban ghi train cuoi danh sach neu vuot ngan sach.
    lengths = {}
    for rk in all_keys:
        with h5py.File(h5_path(args.data, rk), "r") as f:
            lengths[rk] = int(f["data"].shape[1])
    per_sample = N_CH * 2 + 1
    budget = args.gpu_budget_gb * 2 ** 30
    while sum(lengths[rk] for rk in all_keys) * per_sample > budget and len(splits["train"]) > 1:
        dropped = splits["train"].pop()
        all_keys.remove(dropped)
        log(f"Vuot ngan sach {args.gpu_budget_gb} GiB -> bo ban ghi train {rk_name(dropped)}")

    t0 = time.time()
    stats = {}
    for rk in all_keys:
        stats[rk] = run_stats(h5_path(args.data, rk))
    sfreqs = {s["sfreq"] for s in stats.values()}
    if len(sfreqs) != 1:
        raise ValueError(f"Tan so lay mau khong thong nhat: {sfreqs}")
    sfreq = sfreqs.pop()
    if any(s["n_ch"] != N_CH for s in stats.values()):
        raise ValueError("Co ban ghi khong du 306 kenh")
    mean, std, zero_ch = pool_stats([stats[rk] for rk in splits["train"]])
    log(f"Thong ke chuan hoa tu {len(splits['train'])} ban ghi train ({time.time() - t0:.0f}s), "
        f"kenh phuong sai 0: {zero_ch}")

    t0 = time.time()
    store_device = pick_store_device(args.store_device, device,
                                     sum(lengths[rk] for rk in all_keys) * per_sample)
    store = DataStore(args.data, all_keys, mean, std, device, store_device=store_device)
    log(f"Da nap {len(all_keys)} ban ghi len {store_device} (tinh toan tren {device}) ({store.gpu_bytes / 2 ** 30:.2f} GiB, {time.time() - t0:.0f}s)")

    speech_cache = {}
    for rk in all_keys:
        df = pd.read_csv(tsv_path(args.data, rk), sep="\t")
        lab = speech_label_array(df, sfreq)
        speech_cache[rk] = store.set_speech_labels(rk, lab) if lab is not None else 0

    ph2id = {p: i for i, p in enumerate(consts["phonemes"])}
    task_splits = {}
    for task in args.tasks:
        task_splits[task] = {}
        for name, keys in splits.items():
            sp = build_split(args.data, store, keys, task, ph2id, sfreq, speech_cache)
            sp.name = name
            task_splits[task][name] = sp

    inv = dict(constants_source=consts["source"], sfreq=sfreq, n_channels=N_CH,
               preprocessing=PREPROC, clip=CLIP, zero_variance_channels=zero_ch,
               device=str(device), store_gib=store.gpu_bytes / 2 ** 30, splits={})
    for name, keys in splits.items():
        n = sum(stats[rk]["n"] for rk in keys)
        inv["splits"][name] = dict(
            runs=[rk_name(rk) for rk in keys], n_runs=len(keys), samples=int(n),
            hours=n / sfreq / 3600, nonfinite_values=int(sum(stats[rk]["nonfinite"] for rk in keys)),
            raw_std_range_tesla=[float(np.sqrt(min(stats[rk]["var"].min() for rk in keys))),
                                 float(np.sqrt(max(stats[rk]["var"].max() for rk in keys)))],
            windows={t: len(task_splits[t][name]) for t in args.tasks},
        )
        if "speech" in args.tasks:
            c = label_counts(store, task_splits["speech"][name], "speech")
            inv["splits"][name]["speech_points"] = dict(silence=int(c[0]), speech=int(c[1]),
                                                        speech_ratio=float(c[1] / c.sum()))
        if "phoneme" in args.tasks:
            c = label_counts(store, task_splits["phoneme"][name], "phoneme")
            inv["splits"][name]["phoneme_counts"] = {p: int(v) for p, v in zip(consts["phonemes"], c)}
    os.makedirs(args.out, exist_ok=True)
    save_json(inv, os.path.join(args.out, "inventory.json"))
    np.savez(os.path.join(args.out, "norm_stats.npz"), mean=mean, std=std)
    with open(os.path.join(args.out, "splits.json"), "w") as f:
        json.dump(splits, f)
    for name, d in inv["splits"].items():
        log(f"  {name}: {d['n_runs']} ban ghi, {d['hours']:.2f} gio, cua so {d['windows']}, "
            f"NaN/Inf {d['nonfinite_values']}")
    return store, task_splits, consts["phonemes"], sfreq


# ---------------------------------------------------------------------------
# Tong hop ket qua
# ---------------------------------------------------------------------------

def summarize(out: str) -> list:
    rows = []
    for task in ("speech", "phoneme"):
        tdir = os.path.join(out, task)
        if not os.path.isdir(tdir):
            continue
        for exp in ["A0"] + list(EXPERIMENTS):
            d = os.path.join(tdir, exp)
            if not os.path.exists(os.path.join(d, "test.json")):
                continue
            with open(os.path.join(d, "test.json")) as f:
                te = json.load(f)
            with open(os.path.join(d, "val_best.json")) as f:
                va = json.load(f)
            info = {}
            if os.path.exists(os.path.join(d, "info.json")):
                with open(os.path.join(d, "info.json")) as f:
                    info = json.load(f)
            rows.append(dict(task=task, exp=exp, val_f1_macro=va.get("f1_macro"),
                             test_f1_macro=te.get("f1_macro"), test_accuracy=te.get("accuracy"),
                             test_balanced_accuracy=te.get("balanced_accuracy"),
                             test_top5=te.get("top5_accuracy"),
                             test_f1_rep_mean=te.get("f1_macro_rep_mean"),
                             test_f1_rep_std=te.get("f1_macro_rep_std"),
                             best_epoch=info.get("best_epoch"), epochs_run=info.get("epochs_run"),
                             train_minutes=(info.get("train_seconds") or 0) / 60,
                             n_params=info.get("n_params"),
                             pca_val_variance=(info.get("pca") or {}).get("val_variance_ratio")))
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out, "summary.csv"), index=False)
        save_json(rows, os.path.join(out, "summary.json"))
    return rows


def print_summary(rows: list) -> None:
    if not rows:
        print("Chua co ket qua.")
        return
    df = pd.DataFrame(rows)
    cols = ["task", "exp", "val_f1_macro", "test_f1_macro", "test_accuracy", "test_balanced_accuracy",
            "test_top5", "best_epoch", "epochs_run", "train_minutes"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(df[cols].round(4).to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# Du lieu gia lap de chay thu (selftest)
# ---------------------------------------------------------------------------

def make_synthetic_dataset(root: str, run_keys: list, seconds: float = 120.0, sfreq: float = 250.0,
                           seed: int = 0, phonemes: list | None = None) -> None:
    """Tao ban ghi gia co cung dinh dang LibriBrain: h5 (306 x N, Tesla) + events.tsv.
    Tieng noi lam tang bien do o 20 kenh dau; moi am vi them 1 mau khong gian rieng -> mo hinh hoc duoc."""
    phonemes = phonemes or FALLBACK_PHONEMES
    rng = np.random.default_rng(seed)
    patterns = rng.normal(size=(len(phonemes), N_CH))
    kernel = np.exp(-0.5 * ((np.arange(125) - 25) / 8.0) ** 2)
    for r, rk in enumerate(run_keys):
        n = int(seconds * sfreq)
        x = rng.normal(size=(N_CH, n)) * 1e-12
        rows, t = [], 1.0
        while t < seconds - 2:
            dur = rng.uniform(0.25, 0.6)
            rows.append(("word", "w", t, dur))
            pt = t
            while pt < t + dur - 0.05:
                pidx = int(rng.integers(0, 12)) if rng.random() < 0.9 else int(rng.integers(0, len(phonemes)))
                rows.append(("phoneme", f"{phonemes[pidx]}_I", pt, 0.07))
                s = int(pt * sfreq)
                e = min(s + 125, n)
                x[:, s:e] += np.outer(patterns[pidx], kernel[: e - s]) * 1.5e-12
                pt += 0.08
            s, e = int(t * sfreq), int((t + dur) * sfreq)
            x[:20, s:e] += 1.5e-12 * np.sin(np.arange(e - s) / 3.0)
            t += dur
            gap = rng.uniform(0.15, 0.8)
            rows.append(("silence", "", t, gap))
            t += gap
        os.makedirs(os.path.dirname(h5_path(root, rk)), exist_ok=True)
        os.makedirs(os.path.dirname(tsv_path(root, rk)), exist_ok=True)
        with h5py.File(h5_path(root, rk), "w") as f:
            f.create_dataset("data", data=x.astype(np.float32))
            f.attrs["sample_frequency"] = sfreq
        pd.DataFrame(rows, columns=["kind", "segment", "timemeg", "duration"]).to_csv(
            tsv_path(root, rk), sep="\t", index=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pick_store_device(name: str, device: torch.device, need_bytes: int, reserve_gib: float = 2.5) -> torch.device:
    """Noi giu kho du lieu. "auto": GPU neu con du bo nho (chua `reserve_gib` cho mo hinh), nguoc lai RAM."""
    if name != "auto":
        return torch.device(name)
    if device.type != "cuda":
        return device
    free, total = torch.cuda.mem_get_info(device)
    if need_bytes + reserve_gib * 2 ** 30 <= free:
        return device
    log(f"GPU chi con {free / 2 ** 30:.1f}/{total / 2 ** 30:.1f} GiB, kho du lieu can "
        f"{need_bytes / 2 ** 30:.1f} GiB -> giu du lieu tren RAM (cpu), tinh toan tren GPU")
    return torch.device("cpu")


def environment_info(device: torch.device) -> dict:
    info = dict(python=sys.version.split()[0], torch=torch.__version__, numpy=np.__version__,
                platform=platform.platform(), device=str(device))
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    try:
        import pnpl  # type: ignore
        info["pnpl"] = getattr(pnpl, "__version__", "?")
    except Exception:
        info["pnpl"] = None
    return info


def cmd_run_all(args) -> None:
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    consts = load_constants()
    splits = make_splits(args.train_runs, consts, args.splits)
    log(f"Hang so tu {consts['source']} | train {len(splits['train'])} ban ghi, "
        f"validation {splits['validation']}, test {splits['test']} | thiet bi {device}")
    os.makedirs(args.out, exist_ok=True)
    save_json(environment_info(device), os.path.join(args.out, "environment.json"))
    store, task_splits, phonemes, _ = prepare(args, consts, splits, device)
    names = {"speech": ["silence", "speech"], "phoneme": phonemes}
    for task in args.tasks:
        sp = task_splits[task]
        tdir = os.path.join(args.out, task)
        if not os.path.exists(os.path.join(tdir, "A0", "test.json")) or args.force:
            baseline_experiment(task, store, sp, names[task], os.path.join(tdir, "A0"))
        order = args.exps or DEFAULT_ORDER[task]
        for exp in order:
            if exp == "G100" and task != "phoneme":
                continue
            edir = os.path.join(tdir, exp)
            if os.path.exists(os.path.join(edir, "test.json")) and not args.force:
                log(f"[{task}/{exp}] da co ket qua, bo qua")
                continue
            train_experiment(task, exp, store, sp, names[task], edir, args)
            if device.type == "cuda":
                torch.cuda.empty_cache()
    rows = summarize(args.out)
    print_summary(rows)


def cmd_selftest(args) -> None:
    import tempfile

    root = args.root or tempfile.mkdtemp(prefix="meg_selftest_")
    keys = [("0", str(i), "SynthA", "1") for i in range(1, 4)] + [("0", "11", "SynthA", "2"),
                                                                    ("0", "12", "SynthA", "2")]
    make_synthetic_dataset(os.path.join(root, "data"), keys, seconds=args.seconds)
    splits = {"train": keys[:3], "validation": [keys[3]], "test": [keys[4]]}
    sfile = os.path.join(root, "splits.json")
    with open(sfile, "w") as f:
        json.dump(splits, f)
    args.data = os.path.join(root, "data")
    args.out = args.out or os.path.join(root, "results")
    args.splits = sfile
    args.no_download = True
    cmd_run_all(args)
    log(f"Selftest xong. Ket qua: {args.out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data", default="data/LibriBrain")
        sp.add_argument("--train-runs", type=int, default=30,
                        help="So ban ghi train dau tien theo thu tu chuan (<=0: tat ca)")
        sp.add_argument("--splits", default=None, help="JSON {train, validation, test} de ghi de cach chia")

    d = sub.add_parser("download")
    common(d)

    for name in ("run-all", "selftest"):
        r = sub.add_parser(name)
        common(r)
        r.add_argument("--out", default=None if name == "selftest" else "results")
        r.add_argument("--tasks", nargs="+", default=["speech", "phoneme"], choices=list(TASKS))
        r.add_argument("--exps", nargs="+", default=None, choices=list(EXPERIMENTS))
        r.add_argument("--device", default="auto")
        r.add_argument("--store-device", default="auto",
                       help="Noi giu du lieu: auto (GPU neu du bo nho, khong thi RAM) | cuda | cpu")
        r.add_argument("--max-epochs", type=int, default=30)
        r.add_argument("--patience", type=int, default=5)
        r.add_argument("--max-epochs-group", type=int, default=80)
        r.add_argument("--patience-group", type=int, default=10)
        r.add_argument("--group-batch", type=int, default=32)
        r.add_argument("--eval-batch", type=int, default=512)
        r.add_argument("--eval-reps", type=int, default=10, help="So lan gom nhom ngau nhien khi danh gia G100")
        r.add_argument("--pca-windows", type=int, default=2048)
        r.add_argument("--max-batches", type=int, default=0, help="Gioi han so lo moi epoch (de chay thu)")
        r.add_argument("--no-download", action="store_true")
        r.add_argument("--gpu-budget-gb", type=float, default=10.0,
                       help="Ngan sach bo nho cho tin hieu lien tuc tren thiet bi (GiB)")
        r.add_argument("--force", action="store_true", help="Chay lai ca thi nghiem da co ket qua")
        if name == "selftest":
            r.add_argument("--seconds", type=float, default=120.0)
            r.add_argument("--root", default=None, help="Thu muc chua du lieu gia lap (mac dinh: thu muc tam)")

    s = sub.add_parser("summary")
    s.add_argument("--out", default="results")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "download":
        consts = load_constants()
        splits = make_splits(args.train_runs, consts, args.splits)
        download(args.data, splits["train"] + splits["validation"] + splits["test"])
    elif args.cmd == "run-all":
        cmd_run_all(args)
    elif args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "summary":
        print_summary(summarize(args.out))


if __name__ == "__main__":
    main()
