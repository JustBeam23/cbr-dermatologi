# -*- coding: utf-8 -*-
"""
generate_dataset.py
====================
Membangkitkan dataset kasus (case base) sintetis untuk sistem CBR diagnosis
penyakit kulit, berdasarkan profil gejala pada knowledge_base.py.

Setiap kasus dibangkitkan dengan menyamplel nilai atribut dari distribusi
probabilitas/parametrik profil penyakit terkait, ditambah noise untuk
mensimulasikan variasi klinis dan tumpang-tindih gejala antar penyakit
(fitur penting agar evaluasi model tidak trivial/terlalu mudah).

Output: data/dataset_kasus.csv (kolom atribut + label diagnosis)
"""

import csv
import random
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from knowledge_base import ATTRIBUTES, ATTRIBUTE_ORDER, DISEASE_CLASSES, DISEASE_PROFILES

random.seed(42)

N_TOTAL_CASES = 420          # ~42 kasus per kelas (10 kelas) -> dalam rentang 300-500
NOISE_PROB = 0.08            # peluang sebuah atribut kategorikal "tertukar" (noise klinis)


def sample_categorical(dist: dict):
    """Sampling sebuah nilai dari distribusi probabilitas {nilai: prob}."""
    values = list(dist.keys())
    weights = list(dist.values())
    return random.choices(values, weights=weights, k=1)[0]


def sample_numeric(spec: dict):
    """Sampling nilai numerik dari distribusi normal terpotong (truncated)."""
    val = random.gauss(spec["mean"], spec["std"])
    val = max(spec["min"], min(spec["max"], val))
    return round(val)


def maybe_inject_noise(attr_name: str, value):
    """Dengan probabilitas NOISE_PROB, ganti nilai atribut kategorikal/ordinal
    dengan nilai lain dari domain yang sama secara acak. Mensimulasikan variasi
    presentasi klinis riil dan mencegah kelas terpisah sempurna (unrealistic)."""
    if random.random() > NOISE_PROB:
        return value
    attr = ATTRIBUTES[attr_name]
    if attr["type"] in ("categorical", "ordinal"):
        alt = [v for v in attr["domain"] if v != value]
        return random.choice(alt) if alt else value
    if attr["type"] == "binary":
        return 1 - value
    return value  # numeric: tidak di-noise di sini (sudah stokastik dari gauss)


def generate_case(disease: str, case_id: int) -> dict:
    profile = DISEASE_PROFILES[disease]
    case = {"case_id": case_id}
    for attr_name in ATTRIBUTE_ORDER:
        attr = ATTRIBUTES[attr_name]
        spec = profile[attr_name]
        if attr["type"] == "numeric":
            value = sample_numeric(spec)
        else:
            value = sample_categorical(spec)
            value = maybe_inject_noise(attr_name, value)
        case[attr_name] = value
    case["diagnosis"] = disease
    return case


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dataset_kasus.csv")

    cases = []
    case_id = 1
    base_per_class = N_TOTAL_CASES // len(DISEASE_CLASSES)
    remainder = N_TOTAL_CASES % len(DISEASE_CLASSES)

    for i, disease in enumerate(DISEASE_CLASSES):
        n = base_per_class + (1 if i < remainder else 0)
        for _ in range(n):
            cases.append(generate_case(disease, case_id))
            case_id += 1

    random.shuffle(cases)
    # Re-index case_id setelah shuffle agar urut tapi acak distribusinya
    for idx, c in enumerate(cases, start=1):
        c["case_id"] = idx

    fieldnames = ["case_id"] + ATTRIBUTE_ORDER + ["diagnosis"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cases)

    print(f"Dataset berhasil dibuat: {out_path}")
    print(f"Total kasus: {len(cases)}")
    counts = {}
    for c in cases:
        counts[c["diagnosis"]] = counts.get(c["diagnosis"], 0) + 1
    for d, n in counts.items():
        print(f"  - {d}: {n} kasus")


if __name__ == "__main__":
    main()
