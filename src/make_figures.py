# -*- coding: utf-8 -*-
"""Gom ket qua (bundle) va ve bieu do cho bao cao cuoi ky.

  python make_figures.py bundle  --results RESULTS_DIR --out bundle.json
  python make_figures.py figures --bundle bundle.json --out figures/
"""
import argparse
import glob
import json
import os

import numpy as np

EXP_LABEL = {
    "A0": "A0 lớp phổ biến", "A1": "A1 global+PCA64", "A2": "A2 global, 306 kênh",
    "A3": "A3 instance+PCA64", "A4": "A4 +trọng số lớp", "A5": "A5 +tăng cường", "G100": "G100 TB 100 cửa sổ",
}
ORDER = ["A0", "A1", "A2", "A3", "A4", "A5", "G100"]


def make_bundle(results: str) -> dict:
    def load(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    b = {"runs": {}}
    for name in ("inventory", "environment", "summary"):
        p = os.path.join(results, f"{name}.json")
        if os.path.exists(p):
            b[name] = load(p)
    for d in sorted(glob.glob(os.path.join(results, "*", "*"))):
        if not os.path.isdir(d):
            continue
        key = os.path.relpath(d, results).replace(os.sep, "/")
        e = {}
        for n in ("info", "history", "val_best", "test"):
            p = os.path.join(d, f"{n}.json")
            if os.path.exists(p):
                e[n] = load(p)
        b["runs"][key] = e
    return b


def figures(bundle: dict, out: str) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    os.makedirs(out, exist_ok=True)
    runs = bundle["runs"]
    made = []
    blue, grey, orange = "#2a6fdb", "#9aa0a6", "#e8710a"

    # 1. F1-macro tren tap test theo cau hinh, tung bai toan
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, task in zip(axes, ("speech", "phoneme")):
        exps = [e for e in ORDER if f"{task}/{e}" in runs and "test" in runs[f"{task}/{e}"]]
        vals = [runs[f"{task}/{e}"]["test"]["f1_macro"] for e in exps]
        colors = [grey if e == "A0" else (orange if e == "G100" else blue) for e in exps]
        bars = ax.bar(range(len(exps)), vals, color=colors)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(exps)), exps)
        ax.set_title("Speech Detection" if task == "speech" else "Phoneme Classification (39 lớp)")
        ax.set_ylabel("F1-macro (test)")
        ax.set_ylim(0, max(vals + [0.01]) * 1.18)
    fig.tight_layout()
    p = os.path.join(out, "fig1_f1_test.png")
    fig.savefig(p)
    plt.close(fig)
    made.append(p)

    # 2. Duong cong F1-macro validation theo epoch
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, task in zip(axes, ("speech", "phoneme")):
        for e in ORDER[1:]:
            h = runs.get(f"{task}/{e}", {}).get("history")
            if not h:
                continue
            ax.plot([r["epoch"] for r in h], [r["val_f1_macro"] for r in h], marker="o", ms=2.5, label=e)
        ax.set_xlabel("epoch")
        ax.set_ylabel("F1-macro (validation)")
        ax.set_title("Speech Detection" if task == "speech" else "Phoneme Classification")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = os.path.join(out, "fig2_val_curves.png")
    fig.savefig(p)
    plt.close(fig)
    made.append(p)

    # 3. Loss train theo epoch
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, task in zip(axes, ("speech", "phoneme")):
        for e in ORDER[1:]:
            h = runs.get(f"{task}/{e}", {}).get("history")
            if not h:
                continue
            ax.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], marker="o", ms=2.5, label=e)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (train)")
        ax.set_title("Speech Detection" if task == "speech" else "Phoneme Classification")
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    p = os.path.join(out, "fig3_train_loss.png")
    fig.savefig(p)
    plt.close(fig)
    made.append(p)

    # 4. F1 tung am vi theo so mau train (cau hinh don cua so tot nhat va G100)
    ph = [e for e in ORDER[1:] if f"phoneme/{e}" in runs and "test" in runs[f"phoneme/{e}"]]
    single = [e for e in ph if e != "G100"]
    if single:
        best_single = max(single, key=lambda e: runs[f"phoneme/{e}"]["val_best"]["f1_macro"])
        fig, ax = plt.subplots(figsize=(10, 3.8))
        names = list(runs[f"phoneme/{best_single}"]["test"]["per_class"].keys())
        counts = np.array(runs[f"phoneme/{best_single}"]["info"]["train_label_counts"], dtype=float)
        order = np.argsort(-counts)
        x = np.arange(len(names))
        f1s = [runs[f"phoneme/{best_single}"]["test"]["per_class"][names[i]]["f1"] for i in order]
        ax.bar(x - 0.2, f1s, width=0.4, color=blue, label=f"{best_single} (từng cửa sổ)")
        if "G100" in ph:
            f1g = [runs["phoneme/G100"]["test"]["per_class"][names[i]]["f1"] for i in order]
            ax.bar(x + 0.2, f1g, width=0.4, color=orange, label="G100 (trung bình 100 cửa sổ)")
        ax.set_xticks(x, [names[i] for i in order], rotation=90, fontsize=8)
        ax.set_ylabel("F1 (test)")
        ax2 = ax.twinx()
        ax2.plot(x, counts[order], color=grey, lw=1)
        ax2.set_yscale("log")
        ax2.set_ylabel("số cửa sổ train (log)", color=grey)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        ax.set_title("F1 từng âm vị trên test, sắp theo tần suất trong tập train")
        fig.tight_layout()
        p = os.path.join(out, "fig4_per_class_f1.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    # 5. Ma tran nham lan (chuan hoa theo hang) cua cau hinh phoneme tot nhat theo validation
    if ph:
        best = max(ph, key=lambda e: runs[f"phoneme/{e}"]["val_best"]["f1_macro"])
        cm = np.array(runs[f"phoneme/{best}"]["test"]["confusion"], dtype=float)
        names = list(runs[f"phoneme/{best}"]["test"]["per_class"].keys())
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=max(0.05, float(np.percentile(cmn, 99.5))))
        ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(names)), names, fontsize=6)
        ax.set_xlabel("dự đoán")
        ax.set_ylabel("nhãn đúng")
        ax.set_title(f"Ma trận nhầm lẫn (chuẩn hóa theo hàng) – {best}, tập test")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = os.path.join(out, "fig5_confusion.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    # 6. Loi speech theo khoang cach toi ranh gioi
    sp = [e for e in ORDER[1:] if f"speech/{e}" in runs and "test" in runs[f"speech/{e}"]]
    if sp:
        best = max(sp, key=lambda e: runs[f"speech/{e}"]["val_best"]["f1_macro"])
        prof = [b for b in runs[f"speech/{best}"]["test"]["boundary_profile"] if b["n"]]
        labels = [f"{b['range_s'][0]:g}-{b['range_s'][1]:g}s" if b["range_s"][1] < 50 else f">{b['range_s'][0]:g}s"
                  for b in prof]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        vals = [100 * b["error_rate"] for b in prof]
        ax.bar(range(len(prof)), vals, color=blue)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(prof)), labels)
        ax.set_xlabel("khoảng cách tới ranh giới tiếng nói/khoảng lặng gần nhất")
        ax.set_ylabel("tỉ lệ lỗi (%)")
        ax.set_title(f"Lỗi Speech Detection theo vị trí – {best}, tập test")
        fig.tight_layout()
        p = os.path.join(out, "fig6_speech_boundary.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)

    # 7. Phan bo am vi trong tap train
    inv = bundle.get("inventory", {})
    pc = inv.get("splits", {}).get("train", {}).get("phoneme_counts")
    if pc:
        items = sorted(pc.items(), key=lambda kv: -kv[1])
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.bar(range(len(items)), [v for _, v in items], color=blue)
        ax.set_xticks(range(len(items)), [k for k, _ in items], rotation=90, fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("số cửa sổ (log)")
        ax.set_title("Phân bố 39 âm vị trong tập train")
        fig.tight_layout()
        p = os.path.join(out, "fig7_phoneme_distribution.png")
        fig.savefig(p)
        plt.close(fig)
        made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument("--results", required=True)
    b.add_argument("--out", required=True)
    f = sub.add_parser("figures")
    f.add_argument("--bundle", required=True)
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "bundle":
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(make_bundle(a.results), fh, ensure_ascii=False)
    else:
        with open(a.bundle, encoding="utf-8") as fh:
            for p in figures(json.load(fh), a.out):
                print(p)


if __name__ == "__main__":
    main()
