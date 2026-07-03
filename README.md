# Sistem Case-Based Reasoning (CBR) untuk Diagnosis Penyakit Kulit (Dermatologi)

Implementasi sistem penalaran komputer berbasis **Case-Based Reasoning (CBR)** untuk membantu diagnosis awal 10 jenis penyakit kulit berdasarkan gejala klinis, dikembangkan untuk tugas mata kuliah **Penalaran Komputer** — SubCPMK-4, Program Studi Informatika, Universitas Muhammadiyah Malang.

## Daftar Isi

- [Latar Belakang](#latar-belakang)
- [Metodologi](#metodologi)
- [Struktur Repository](#struktur-repository)
- [Instalasi](#instalasi)
- [Cara Menjalankan](#cara-menjalankan)
- [Hasil Evaluasi](#hasil-evaluasi)
- [Penyakit yang Dicakup](#penyakit-yang-dicakup)

## Latar Belakang

Diagnosis penyakit kulit sering kali sulit dilakukan oleh tenaga non-spesialis karena kemiripan gejala antar penyakit (misalnya gatal dan lesi kemerahan muncul pada banyak kondisi berbeda). Sistem ini menerapkan pendekatan **CBR**, yaitu metode penalaran yang menyelesaikan masalah baru dengan mengacu pada solusi dari kasus-kasus serupa yang pernah ditangani sebelumnya, untuk memberikan usulan diagnosis awal berdasarkan basis kasus historis.

## Metodologi

Sistem mengikuti siklus CBR klasik (Aamodt & Plaza, 1994) dengan 4 tahap:

1. **Retrieve** — Mengambil _k_ kasus paling mirip dari basis kasus menggunakan **Weighted Local-Global Similarity**, mengombinasikan _exact match_ (atribut kategorikal/biner), jarak ordinal ternormalisasi (atribut tingkatan seperti intensitas gatal), dan jarak numerik ternormalisasi min-max (durasi keluhan).
2. **Reuse** — Mengadaptasi solusi melalui _weighted majority voting_ dari kasus-kasus yang diambil, dengan bobot suara berupa skor similarity.
3. **Revise** — Memvalidasi solusi usulan terhadap label sebenarnya (mode evaluasi) atau melalui konfirmasi pakar (mode produksi).
4. **Retain** — Menyimpan kasus baru yang sudah tervalidasi ke dalam basis kasus untuk pembelajaran berkelanjutan.

Lihat diagram lengkap pada `results/cbr_cycle_diagram.png`.

## Struktur Repository

```
cbr-dermatologi/
├── README.md
├── data/
│   └── dataset_kasus.csv          # 420 kasus sintetis (10 kelas penyakit kulit)
├── src/
│   ├── knowledge_base.py          # Definisi atribut, bobot, dan profil gejala tiap penyakit
│   ├── generate_dataset.py        # Generator dataset sintetis dari knowledge base
│   ├── cbr_engine.py              # Engine CBR inti (Retrieve-Reuse-Revise-Retain)
│   ├── evaluate.py                # Evaluasi: holdout, 5-fold CV, sensitivitas k
│   ├── make_plots.py              # Visualisasi hasil evaluasi
│   └── make_cbr_diagram.py        # Diagram siklus CBR
├── results/
│   ├── confusion_matrix.csv / .png
│   ├── per_class_metrics.csv / .png
│   ├── k_sensitivity.csv / .png
│   ├── cv_folds.png
│   ├── cbr_cycle_diagram.png
│   └── metrics_summary.json
└── docs/
    └── (artikel JOIV & slide presentasi)
```

## Instalasi

Membutuhkan Python 3.8+ dan beberapa pustaka standar.

```bash
git clone https://github.com/JustBeam23/cbr-dermatologi.git
cd cbr-dermatologi
pip install matplotlib numpy
```

## Cara Menjalankan

Jalankan tahapan berikut secara berurutan dari dalam folder `src/`:

```bash
cd src

# 1. Bangkitkan dataset kasus sintetis (420 kasus, 10 kelas)
python3 generate_dataset.py

# 2. Jalankan evaluasi (holdout 80:20, 5-fold CV, sensitivitas parameter k)
python3 evaluate.py

# 3. Hasilkan visualisasi (confusion matrix, metrik per kelas, dll.)
python3 make_plots.py

# 4. Hasilkan diagram siklus CBR
python3 make_cbr_diagram.py
```

Seluruh hasil (CSV, JSON, PNG) akan tersimpan otomatis ke folder `results/`.

### Menggunakan engine CBR secara langsung

```python
from cbr_engine import load_case_base, diagnose

case_base = load_case_base("../data/dataset_kasus.csv")

query_baru = {
    "lokasi_lesi": "lipatan_kulit",
    "jenis_lesi_primer": "papula",
    "warna_lesi": "merah",
    "gatal": "berat",
    "nyeri": 0,
    "durasi_keluhan_hari": 30,
    "sebaran": "simetris_bilateral",
    "demam": 0,
    "riwayat_kontak_alergen": 0,
    "riwayat_keluarga_atopi": 1,
}

hasil = diagnose(query_baru, case_base, k=5)
print(hasil["proposed_diagnosis"])   # contoh: "Dermatitis Atopik"
print(hasil["confidence"])           # contoh: 0.74
```

## Hasil Evaluasi

| Skema Evaluasi                | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) |
| ----------------------------- | -------- | ----------------- | -------------- | ---------------- |
| Holdout (80:20, k=5)          | 0.726    | 0.744             | 0.749          | 0.722            |
| 5-Fold Cross Validation (k=5) | 0.683    | 0.685             | 0.699          | 0.677            |

Detail lengkap, termasuk metrik per kelas dan analisis sensitivitas parameter _k_, tersedia di `results/metrics_summary.json` serta dijelaskan pada artikel ilmiah (`docs/`).

## Penyakit yang Dicakup

1. Dermatitis Atopik (Eksim)
2. Psoriasis
3. Tinea (Dermatofitosis)
4. Skabies
5. Dermatitis Kontak
6. Urtikaria
7. Akne Vulgaris
8. Herpes Zoster
9. Vitiligo
10. Folikulitis

## Catatan Penting

Dataset yang digunakan bersifat **sintetis** (dibangkitkan secara terprogram dari profil gejala klinis umum tiap penyakit), dibuat untuk tujuan pembelajaran dan demonstrasi metode CBR pada mata kuliah Penalaran Komputer. Sistem ini **bukan alat diagnosis medis resmi** dan tidak dimaksudkan untuk menggantikan pemeriksaan oleh dokter/dokter spesialis kulit.

## Penulis

Tugas SubCPMK-4 — Mata Kuliah Penalaran Komputer
Program Studi Informatika, Fakultas Teknik, Universitas Muhammadiyah Malang
Semester Genap T.A. 2025/2026
