# -*- coding: utf-8 -*-
"""Khoang tin cay bootstrap cho F1-macro tren tap test va so sanh ghep cap giua cac cau hinh.

Doc test_predictions.npz cua tung thi nghiem (do meg_pipeline.py ghi ra), lay mau lai
cac don vi test co hoan lai va tinh lai F1-macro:
  - speech: don vi la tung cua so 2,5 s (giu nguyen 625 nhan theo thoi gian ben trong cua so);
  - phoneme: don vi la tung cua so 0,5 s.
So sanh ghep cap dung cung chi so lay mau cho hai cau hinh, nen phan bo hieu so phan anh
dung su khac nhau giua hai mo hinh tren cung du lieu test.

  python analysis_bootstrap.py --results results --out results/bootstrap.json --n-boot 1000
"""
import argparse
import json
import os

import numpy as np

COMPARISONS = [
    ("A2", "A1", "Bo PCA (306 kenh) so voi PCA 64"),
    ("A3", "A1", "Them instance norm"),
    ("A4", "A3", "Them trong so lop 1/sqrt(n)"),
    ("A5", "A4", "Them tang cuong du lieu"),
]
N_CLASSES = {"speech": 2, "phoneme": 39}


def f1_macro_batch(cms: np.ndarray) -> np.ndarray:
    """cms (B, C, C) -> (B,) F1-macro tren cac lop co mat trong nhan dung hoac du doan.

    Cung quy uoc voi meg_pipeline.metrics_from_cm (va scikit-learn)."""
    cms = np.asarray(cms, dtype=np.float64)
    tp = np.diagonal(cms, axis1=1, axis2=2)
    true = cms.sum(2)
    pred = cms.sum(1)
    denom = 2 * tp + (pred - tp) + (true - tp)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    present = (true > 0) | (pred > 0)
    return (f1 * present).sum(1) / np.maximum(present.sum(1), 1)


def unit_codes(y: np.ndarray, p: np.ndarray, C: int):
    """Tra ve ham (chi so don vi -> ma tran nham lan C*C) cho tung kieu du lieu."""
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p).astype(np.int64)
    if y.ndim == 2:                      # speech: (N cua so, T thoi diem)
        code = y * C + p
        U = np.stack([(code == k).sum(1) for k in range(C * C)], axis=1)   # (N, C*C)
        return len(y), lambda ix: U[ix].sum(0)
    code = y * C + p                     # phoneme: (N cua so,)
    return len(y), lambda ix: np.bincount(code[ix], minlength=C * C)


def bootstrap_f1(y, p, C: int, idx: np.ndarray) -> tuple:
    """F1-macro diem va F1-macro tren tung mau bootstrap (idx: B x N chi so)."""
    n, cm_of = unit_codes(y, p, C)
    full = f1_macro_batch(cm_of(np.arange(n)).reshape(1, C, C))[0]
    boots = f1_macro_batch(np.stack([cm_of(ix) for ix in idx]).reshape(-1, C, C))
    return float(full), boots


def ci(a: np.ndarray, level: float = 0.95) -> list:
    lo, hi = np.quantile(a, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [float(lo), float(hi)]


def run(results: str, n_boot: int = 1000, seed: int = 0) -> dict:
    out = {"n_boot": n_boot, "seed": seed, "experiments": {}, "comparisons": {}}
    for task, C in N_CLASSES.items():
        preds = {}
        for exp in ("A1", "A2", "A3", "A4", "A5"):
            path = os.path.join(results, task, exp, "test_predictions.npz")
            if os.path.exists(path):
                with np.load(path) as z:
                    preds[exp] = (z["y"], z["p"])
        if not preds:
            continue
        n = len(next(iter(preds.values()))[0])
        idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        boots = {}
        for exp, (y, p) in preds.items():
            if len(y) != n:
                raise ValueError(f"{task}/{exp}: so don vi test {len(y)} khac {n}")
            f1, b = bootstrap_f1(y, p, C, idx)
            boots[exp] = b
            out["experiments"][f"{task}/{exp}"] = dict(f1_macro=f1, ci95=ci(b), boot_std=float(b.std()))
        comps = []
        for a, b, label in COMPARISONS:
            if a in boots and b in boots:
                d = boots[a] - boots[b]
                fa = out["experiments"][f"{task}/{a}"]["f1_macro"]
                fb = out["experiments"][f"{task}/{b}"]["f1_macro"]
                comps.append(dict(a=a, b=b, label=label, diff=fa - fb, ci95=ci(d),
                                  frac_le_0=float((d <= 0).mean()), frac_ge_0=float((d >= 0).mean())))
        out["comparisons"][task] = comps
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = run(args.results, args.n_boot, args.seed)
    path = args.out or os.path.join(args.results, "bootstrap.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    for k, v in res["experiments"].items():
        print(f"{k:14s} F1 {v['f1_macro']:.4f}  CI95 [{v['ci95'][0]:.4f}, {v['ci95'][1]:.4f}]")
    for task, comps in res["comparisons"].items():
        for c in comps:
            print(f"{task:8s} {c['a']}-{c['b']}: {c['diff']:+.4f}  CI95 [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]"
                  f"  P(<=0)={c['frac_le_0']:.3f}")
    print("Da ghi", path)


if __name__ == "__main__":
    main()
