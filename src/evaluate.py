# -*- coding: utf-8 -*-
"""
evaluate.py
===========
Evaluasi performa sistem CBR diagnosis penyakit kulit menggunakan skema
train-test split (80:20) dan 5-fold cross validation, dengan metrik:
Accuracy, Precision (macro), Recall (macro), F1-Score (macro), serta
confusion matrix.

Juga melakukan eksperimen sensitivitas terhadap parameter k (jumlah
tetangga terdekat yang di-retrieve) untuk analisis pada bagian Diskusi.

Output:
    results/metrics_summary.json
    results/confusion_matrix.csv
    results/k_sensitivity.csv
    results/per_class_metrics.csv
"""

import os
import sys
import csv
import json
import random

sys.path.insert(0, os.path.dirname(__file__))
from knowledge_base import DISEASE_CLASSES
from cbr_engine import load_case_base, retrieve, reuse

random.seed(7)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dataset_kasus.csv")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

K_NEIGHBORS = 5  # nilai k default untuk evaluasi utama


def predict(query, case_base, k=K_NEIGHBORS):
    retrieved = retrieve(query, case_base, k=k)
    proposed, confidence, _ = reuse(retrieved)
    return proposed, confidence


def confusion_matrix(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    cm = [[0] * n for _ in range(n)]
    for yt, yp in zip(y_true, y_pred):
        cm[idx[yt]][idx[yp]] += 1
    return cm


def precision_recall_f1_per_class(cm, labels):
    n = len(labels)
    results = {}
    for i, label in enumerate(labels):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(n)) - tp
        fn = sum(cm[i][c] for c in range(n)) - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        results[label] = {"precision": precision, "recall": recall, "f1_score": f1,
                           "support": sum(cm[i])}
    return results


def macro_average(per_class):
    n = len(per_class)
    precision = sum(v["precision"] for v in per_class.values()) / n
    recall = sum(v["recall"] for v in per_class.values()) / n
    f1 = sum(v["f1_score"] for v in per_class.values()) / n
    return precision, recall, f1


def accuracy(y_true, y_pred):
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    return correct / len(y_true) if y_true else 0.0


def train_test_split(cases, test_ratio=0.2):
    cases_shuffled = cases[:]
    random.shuffle(cases_shuffled)
    n_test = int(len(cases_shuffled) * test_ratio)
    test = cases_shuffled[:n_test]
    train = cases_shuffled[n_test:]
    return train, test


def run_holdout_evaluation(all_cases, k=K_NEIGHBORS):
    train, test = train_test_split(all_cases, test_ratio=0.2)
    y_true, y_pred, confidences = [], [], []
    for query in test:
        pred, conf = predict(query, train, k=k)
        y_true.append(query["diagnosis"])
        y_pred.append(pred)
        confidences.append(conf)

    labels = DISEASE_CLASSES
    cm = confusion_matrix(y_true, y_pred, labels)
    per_class = precision_recall_f1_per_class(cm, labels)
    macro_p, macro_r, macro_f1 = macro_average(per_class)
    acc = accuracy(y_true, y_pred)
    avg_conf = sum(confidences) / len(confidences)

    return {
        "n_train": len(train), "n_test": len(test),
        "accuracy": acc, "macro_precision": macro_p,
        "macro_recall": macro_r, "macro_f1": macro_f1,
        "avg_confidence": avg_conf,
        "confusion_matrix": cm, "per_class": per_class, "labels": labels,
    }


def run_kfold_cross_validation(all_cases, k_folds=5, k_neighbors=K_NEIGHBORS):
    cases_shuffled = all_cases[:]
    random.shuffle(cases_shuffled)
    fold_size = len(cases_shuffled) // k_folds
    fold_metrics = []

    for fold_i in range(k_folds):
        start = fold_i * fold_size
        end = start + fold_size if fold_i < k_folds - 1 else len(cases_shuffled)
        test = cases_shuffled[start:end]
        train = cases_shuffled[:start] + cases_shuffled[end:]

        y_true, y_pred = [], []
        for query in test:
            pred, _ = predict(query, train, k=k_neighbors)
            y_true.append(query["diagnosis"])
            y_pred.append(pred)

        cm = confusion_matrix(y_true, y_pred, DISEASE_CLASSES)
        per_class = precision_recall_f1_per_class(cm, DISEASE_CLASSES)
        macro_p, macro_r, macro_f1 = macro_average(per_class)
        acc = accuracy(y_true, y_pred)
        fold_metrics.append({
            "fold": fold_i + 1, "accuracy": acc,
            "macro_precision": macro_p, "macro_recall": macro_r, "macro_f1": macro_f1,
        })

    avg = {
        "accuracy": sum(f["accuracy"] for f in fold_metrics) / k_folds,
        "macro_precision": sum(f["macro_precision"] for f in fold_metrics) / k_folds,
        "macro_recall": sum(f["macro_recall"] for f in fold_metrics) / k_folds,
        "macro_f1": sum(f["macro_f1"] for f in fold_metrics) / k_folds,
    }
    return fold_metrics, avg


def run_k_sensitivity_analysis(all_cases, k_values=(1, 3, 5, 7, 9, 11)):
    train, test = train_test_split(all_cases, test_ratio=0.2)
    results = []
    for k in k_values:
        y_true, y_pred = [], []
        for query in test:
            pred, _ = predict(query, train, k=k)
            y_true.append(query["diagnosis"])
            y_pred.append(pred)
        cm = confusion_matrix(y_true, y_pred, DISEASE_CLASSES)
        per_class = precision_recall_f1_per_class(cm, DISEASE_CLASSES)
        macro_p, macro_r, macro_f1 = macro_average(per_class)
        acc = accuracy(y_true, y_pred)
        results.append({"k": k, "accuracy": acc, "macro_precision": macro_p,
                         "macro_recall": macro_r, "macro_f1": macro_f1})
    return results


def main():
    all_cases = load_case_base(DATA_PATH)
    print(f"Total kasus dimuat: {len(all_cases)}")

    # 1) Holdout evaluation (80:20)
    print("\n=== Evaluasi Holdout (80:20 train-test split, k=5) ===")
    holdout = run_holdout_evaluation(all_cases, k=K_NEIGHBORS)
    print(f"Train: {holdout['n_train']} | Test: {holdout['n_test']}")
    print(f"Accuracy        : {holdout['accuracy']:.4f}")
    print(f"Macro Precision : {holdout['macro_precision']:.4f}")
    print(f"Macro Recall    : {holdout['macro_recall']:.4f}")
    print(f"Macro F1-Score  : {holdout['macro_f1']:.4f}")
    print(f"Avg. Confidence : {holdout['avg_confidence']:.4f}")

    # Simpan confusion matrix
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.csv")
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Actual\\Predicted"] + holdout["labels"])
        for label, row in zip(holdout["labels"], holdout["confusion_matrix"]):
            writer.writerow([label] + row)
    print(f"\nConfusion matrix disimpan: {cm_path}")

    # Simpan per-class metrics
    pc_path = os.path.join(RESULTS_DIR, "per_class_metrics.csv")
    with open(pc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Diagnosis", "Precision", "Recall", "F1-Score", "Support"])
        for label, m in holdout["per_class"].items():
            writer.writerow([label, f"{m['precision']:.4f}", f"{m['recall']:.4f}",
                              f"{m['f1_score']:.4f}", m["support"]])
    print(f"Per-class metrics disimpan: {pc_path}")

    # 2) 5-Fold Cross Validation
    print("\n=== 5-Fold Cross Validation (k=5) ===")
    fold_metrics, avg_cv = run_kfold_cross_validation(all_cases, k_folds=5, k_neighbors=K_NEIGHBORS)
    for fm in fold_metrics:
        print(f"Fold {fm['fold']}: Acc={fm['accuracy']:.4f} F1={fm['macro_f1']:.4f}")
    print(f"Rata-rata -> Acc={avg_cv['accuracy']:.4f} P={avg_cv['macro_precision']:.4f} "
          f"R={avg_cv['macro_recall']:.4f} F1={avg_cv['macro_f1']:.4f}")

    # 3) K-Sensitivity analysis
    print("\n=== Analisis Sensitivitas Parameter k ===")
    k_sens = run_k_sensitivity_analysis(all_cases)
    k_sens_path = os.path.join(RESULTS_DIR, "k_sensitivity.csv")
    with open(k_sens_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["k", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1-Score"])
        for r in k_sens:
            print(f"k={r['k']:>2}: Acc={r['accuracy']:.4f} P={r['macro_precision']:.4f} "
                  f"R={r['macro_recall']:.4f} F1={r['macro_f1']:.4f}")
            writer.writerow([r["k"], f"{r['accuracy']:.4f}", f"{r['macro_precision']:.4f}",
                              f"{r['macro_recall']:.4f}", f"{r['macro_f1']:.4f}"])
    print(f"K-sensitivity disimpan: {k_sens_path}")

    # 4) Simpan ringkasan keseluruhan (JSON)
    summary = {
        "holdout": {
            "n_train": holdout["n_train"], "n_test": holdout["n_test"],
            "accuracy": holdout["accuracy"], "macro_precision": holdout["macro_precision"],
            "macro_recall": holdout["macro_recall"], "macro_f1": holdout["macro_f1"],
            "avg_confidence": holdout["avg_confidence"],
        },
        "cross_validation_5fold": {"per_fold": fold_metrics, "average": avg_cv},
        "k_sensitivity": k_sens,
    }
    summary_path = os.path.join(RESULTS_DIR, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nRingkasan lengkap disimpan: {summary_path}")


if __name__ == "__main__":
    main()
