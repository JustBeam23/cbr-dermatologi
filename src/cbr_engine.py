# -*- coding: utf-8 -*-
"""
cbr_engine.py
=============
Implementasi inti sistem Case-Based Reasoning (CBR) untuk diagnosis penyakit
kulit, mencakup 4 tahap siklus CBR (Aamodt & Plaza, 1994):

    1. RETRIEVE  : mengambil k kasus paling mirip dari case base menggunakan
                   Weighted Local-Global Similarity.
    2. REUSE     : mengadaptasi solusi (diagnosis) dari kasus-kasus terdekat
                   melalui voting mayoritas berbobot similarity.
    3. REVISE    : memvalidasi/mengoreksi solusi usulan terhadap label
                   sebenarnya (pada konteks evaluasi offline) atau melalui
                   konfirmasi pakar (pada penggunaan riil).
    4. RETAIN    : menyimpan kasus baru (beserta solusi yang sudah
                   divalidasi) ke dalam case base agar sistem terus belajar.

Local similarity function per tipe atribut:
    - categorical : 1 jika sama persis, 0 jika berbeda (exact match)
    - binary      : 1 jika sama, 0 jika berbeda
    - ordinal     : 1 - (|posisi_a - posisi_b| / (jumlah_level - 1))
    - numeric     : 1 - (|a - b| / range_atribut)   [dinormalisasi min-max]

Global similarity = sigma( w_i * local_sim_i ) / sigma(w_i)
"""

import os
import sys
import csv

sys.path.insert(0, os.path.dirname(__file__))
from knowledge_base import ATTRIBUTES, ATTRIBUTE_ORDER


def local_similarity(attr_name: str, val_a, val_b) -> float:
    """Menghitung local similarity antara dua nilai pada satu atribut."""
    attr = ATTRIBUTES[attr_name]
    t = attr["type"]

    if t == "categorical":
        return 1.0 if val_a == val_b else 0.0

    if t == "binary":
        val_a, val_b = int(val_a), int(val_b)
        return 1.0 if val_a == val_b else 0.0

    if t == "ordinal":
        domain = attr["domain"]
        idx_a = domain.index(val_a)
        idx_b = domain.index(val_b)
        max_dist = len(domain) - 1
        if max_dist == 0:
            return 1.0
        return 1.0 - (abs(idx_a - idx_b) / max_dist)

    if t == "numeric":
        val_a, val_b = float(val_a), float(val_b)
        lo, hi = attr["domain"][0], attr["domain"][1]
        rng = hi - lo
        if rng == 0:
            return 1.0
        return 1.0 - (abs(val_a - val_b) / rng)

    raise ValueError(f"Tipe atribut tidak dikenal: {t}")


def global_similarity(case_query: dict, case_target: dict) -> float:
    """
    Weighted Local-Global Similarity:
        GS(Q, C) = sum(w_i * sim_i(Q_i, C_i)) / sum(w_i)
    """
    total_weight = 0.0
    weighted_sum = 0.0
    for attr_name in ATTRIBUTE_ORDER:
        w = ATTRIBUTES[attr_name]["weight"]
        sim = local_similarity(attr_name, case_query[attr_name], case_target[attr_name])
        weighted_sum += w * sim
        total_weight += w
    return weighted_sum / total_weight if total_weight > 0 else 0.0


def retrieve(query: dict, case_base: list, k: int = 5):
    """
    Tahap RETRIEVE: mengembalikan k kasus dengan similarity tertinggi
    terhadap query, diurutkan menurun.
    Mengembalikan list of tuple (similarity_score, case_dict).
    """
    scored = [(global_similarity(query, c), c) for c in case_base]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def reuse(retrieved_cases: list) -> tuple:
    """
    Tahap REUSE: mengadaptasi solusi dari kasus-kasus terdekat melalui
    weighted majority voting berdasarkan similarity score sebagai bobot suara.
    Mengembalikan (diagnosis_terpilih, confidence_score, vote_breakdown).
    """
    votes = {}
    for sim, case in retrieved_cases:
        diag = case["diagnosis"]
        votes[diag] = votes.get(diag, 0.0) + sim

    total_votes = sum(votes.values())
    if total_votes == 0:
        return None, 0.0, votes

    best_diag = max(votes, key=votes.get)
    confidence = votes[best_diag] / total_votes
    return best_diag, confidence, votes


def revise(proposed_diagnosis: str, true_diagnosis: str = None) -> dict:
    """
    Tahap REVISE: pada mode evaluasi offline, solusi usulan dibandingkan
    dengan label sebenarnya (ground truth) -- mensimulasikan proses validasi
    oleh pakar/dokter. Mengembalikan status revisi.

    Pada mode penggunaan riil (tanpa ground truth), tahap ini akan berupa
    konfirmasi/koreksi manual oleh dokter/pakar dermatologi sebelum solusi
    di-retain ke case base.
    """
    if true_diagnosis is None:
        return {"status": "menunggu_validasi_pakar", "final_diagnosis": proposed_diagnosis}

    is_correct = (proposed_diagnosis == true_diagnosis)
    final = true_diagnosis if not is_correct else proposed_diagnosis
    return {
        "status": "tervalidasi_benar" if is_correct else "direvisi_oleh_pakar",
        "final_diagnosis": final,
        "proposed": proposed_diagnosis,
        "is_correct": is_correct,
    }


def retain(case_base: list, new_case: dict, revision_result: dict, retain_only_correct=False):
    """
    Tahap RETAIN: menambahkan kasus baru (dengan solusi final hasil revise)
    ke dalam case base, sehingga sistem dapat terus belajar dari pengalaman
    baru (incremental learning, ciri khas CBR).

    retain_only_correct: jika True, hanya kasus dengan diagnosis benar yang
    disimpan langsung; kasus salah dapat ditandai untuk audit pakar lebih lanjut
    (di sini tetap disimpan dengan label final yang sudah direvisi pakar).
    """
    case_to_store = dict(new_case)
    case_to_store["diagnosis"] = revision_result["final_diagnosis"]
    if retain_only_correct and not revision_result.get("is_correct", True):
        return case_base  # tidak ditambahkan, menunggu audit pakar
    case_base.append(case_to_store)
    return case_base


def load_case_base(csv_path: str) -> list:
    """Memuat case base dari file CSV."""
    cases = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            case = {"case_id": int(row["case_id"])}
            for attr_name in ATTRIBUTE_ORDER:
                attr = ATTRIBUTES[attr_name]
                raw = row[attr_name]
                if attr["type"] == "numeric":
                    case[attr_name] = float(raw)
                elif attr["type"] == "binary":
                    case[attr_name] = int(raw)
                else:
                    case[attr_name] = raw
            case["diagnosis"] = row["diagnosis"]
            cases.append(case)
    return cases


def diagnose(query: dict, case_base: list, k: int = 5, true_diagnosis: str = None):
    """
    Menjalankan siklus CBR lengkap (Retrieve -> Reuse -> Revise) untuk satu
    query kasus baru. RETAIN dilakukan terpisah oleh pemanggil jika diinginkan.
    """
    retrieved = retrieve(query, case_base, k=k)
    proposed, confidence, votes = reuse(retrieved)
    revision = revise(proposed, true_diagnosis)
    return {
        "retrieved": retrieved,
        "proposed_diagnosis": proposed,
        "confidence": confidence,
        "vote_breakdown": votes,
        "revision": revision,
    }
