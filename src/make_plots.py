# -*- coding: utf-8 -*-
"""
make_plots.py
=============
Menghasilkan visualisasi hasil evaluasi sistem CBR untuk dilampirkan pada
artikel ilmiah dan slide presentasi:
    1. Confusion matrix (heatmap)
    2. Per-class Precision/Recall/F1-Score (bar chart)
    3. Sensitivitas parameter k (line chart)
    4. Perbandingan hasil 5-fold cross validation (bar chart)
"""

import os
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
})

DISEASE_SHORT = {
    "Dermatitis Atopik": "D. Atopik",
    "Psoriasis": "Psoriasis",
    "Tinea (Dermatofitosis)": "Tinea",
    "Skabies": "Skabies",
    "Dermatitis Kontak": "D. Kontak",
    "Urtikaria": "Urtikaria",
    "Akne Vulgaris": "Akne",
    "Herpes Zoster": "H. Zoster",
    "Vitiligo": "Vitiligo",
    "Folikulitis": "Folikulitis",
}


def plot_confusion_matrix():
    path = os.path.join(RESULTS_DIR, "confusion_matrix.csv")
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        labels = header[1:]
        matrix = []
        for row in reader:
            matrix.append([int(x) for x in row[1:]])
    matrix = np.array(matrix)
    short_labels = [DISEASE_SHORT.get(l, l) for l in labels]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(short_labels)))
    ax.set_yticks(range(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right")
    ax.set_yticklabels(short_labels)
    ax.set_xlabel("Prediksi (CBR)")
    ax.set_ylabel("Aktual")
    ax.set_title("Confusion Matrix - Sistem CBR Diagnosis Penyakit Kulit")

    thresh = matrix.max() / 2.0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center",
                         color="white" if val > thresh else "black", fontsize=8)

    fig.colorbar(im, ax=ax, label="Jumlah Kasus")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Tersimpan: {out}")


def plot_per_class_metrics():
    path = os.path.join(RESULTS_DIR, "per_class_metrics.csv")
    labels, precision, recall, f1 = [], [], [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(DISEASE_SHORT.get(row["Diagnosis"], row["Diagnosis"]))
            precision.append(float(row["Precision"]))
            recall.append(float(row["Recall"]))
            f1.append(float(row["F1-Score"]))

    x = np.arange(len(labels))
    width = 0.26

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width, precision, width, label="Precision", color="#1C7293")
    ax.bar(x, recall, width, label="Recall", color="#065A82")
    ax.bar(x + width, f1, width, label="F1-Score", color="#21295C")

    ax.set_ylabel("Skor")
    ax.set_title("Precision, Recall, dan F1-Score per Kelas Penyakit")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "per_class_metrics.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Tersimpan: {out}")


def plot_k_sensitivity():
    path = os.path.join(RESULTS_DIR, "k_sensitivity.csv")
    ks, acc, prec, rec, f1 = [], [], [], [], []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ks.append(int(row["k"]))
            acc.append(float(row["Accuracy"]))
            prec.append(float(row["Macro Precision"]))
            rec.append(float(row["Macro Recall"]))
            f1.append(float(row["Macro F1-Score"]))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(ks, acc, marker="o", label="Accuracy", color="#065A82", linewidth=2)
    ax.plot(ks, prec, marker="s", label="Precision (macro)", color="#1C7293", linewidth=2)
    ax.plot(ks, rec, marker="^", label="Recall (macro)", color="#21295C", linewidth=2)
    ax.plot(ks, f1, marker="d", label="F1-Score (macro)", color="#F96167", linewidth=2)

    ax.set_xlabel("Nilai k (jumlah tetangga terdekat)")
    ax.set_ylabel("Skor")
    ax.set_title("Sensitivitas Performa terhadap Parameter k")
    ax.set_xticks(ks)
    ax.set_ylim(0.5, 0.8)
    ax.legend()
    ax.grid(linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "k_sensitivity.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Tersimpan: {out}")


def plot_cv_folds():
    summary_path = os.path.join(RESULTS_DIR, "metrics_summary.json")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    folds = summary["cross_validation_5fold"]["per_fold"]
    fold_labels = [f"Fold {f['fold']}" for f in folds]
    acc = [f["accuracy"] for f in folds]
    f1 = [f["macro_f1"] for f in folds]

    x = np.arange(len(fold_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(x - width / 2, acc, width, label="Accuracy", color="#065A82")
    ax.bar(x + width / 2, f1, width, label="F1-Score (macro)", color="#F96167")
    avg_acc = summary["cross_validation_5fold"]["average"]["accuracy"]
    ax.axhline(avg_acc, color="gray", linestyle="--", linewidth=1,
               label=f"Rata-rata Akurasi ({avg_acc:.2f})")

    ax.set_ylabel("Skor")
    ax.set_title("Hasil 5-Fold Cross Validation")
    ax.set_xticks(x)
    ax.set_xticklabels(fold_labels)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "cv_folds.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    plot_confusion_matrix()
    plot_per_class_metrics()
    plot_k_sensitivity()
    plot_cv_folds()
