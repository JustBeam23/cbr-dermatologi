# -*- coding: utf-8 -*-
"""
knowledge_base.py
==================
Basis pengetahuan (domain knowledge) untuk sistem Case-Based Reasoning (CBR)
diagnosis penyakit kulit (dermatologi).

Berisi:
1. Definisi atribut kasus (fitur gejala) beserta tipe dan domain nilainya.
2. Bobot kepentingan tiap atribut (digunakan pada tahap RETRIEVE).
3. Profil gejala khas (prototipe) untuk 10 kelas penyakit kulit, yang menjadi
   dasar pembangkitan kasus sintetis pada generate_dataset.py.

Catatan: Profil gejala disusun merujuk pada karakteristik klinis umum yang
banyak dijelaskan pada literatur dermatologi dasar (mis. lokasi lesi khas,
jenis lesi primer, ada/tidaknya gatal, durasi keluhan, dsb). Data kasus yang
dibangkitkan bersifat SINTETIS untuk keperluan akademik, bukan data pasien riil.
"""

# ---------------------------------------------------------------------------
# 1. DEFINISI ATRIBUT KASUS
# ---------------------------------------------------------------------------
# Setiap atribut memiliki:
#   - type   : "categorical" | "binary" | "ordinal" | "numeric"
#   - domain : daftar nilai yang valid (untuk categorical/ordinal)
#   - weight : bobot kepentingan atribut pada perhitungan similarity (0-1)

ATTRIBUTES = {
    "lokasi_lesi": {
        "type": "categorical",
        "domain": ["wajah", "kulit_kepala", "lipatan_kulit", "tangan_kaki",
                   "badan", "punggung", "dada", "area_genital", "seluruh_tubuh",
                   "sela_jari", "area_terbuka_terpapar_matahari"],
        "weight": 0.18,
    },
    "jenis_lesi_primer": {
        "type": "categorical",
        "domain": ["makula", "papula", "vesikel", "pustula", "plak",
                   "nodul", "skuama", "komedo", "bula"],
        "weight": 0.20,
    },
    "warna_lesi": {
        "type": "categorical",
        "domain": ["merah", "merah_keperakan", "putih_hipopigmentasi",
                   "coklat_kehitaman", "merah_kecoklatan", "normal_skin_tone"],
        "weight": 0.10,
    },
    "gatal": {
        "type": "ordinal",
        "domain": ["tidak_ada", "ringan", "sedang", "berat"],
        "weight": 0.14,
    },
    "nyeri": {
        "type": "binary",
        "domain": [0, 1],
        "weight": 0.07,
    },
    "durasi_keluhan_hari": {
        "type": "numeric",
        "domain": [1, 365],   # dalam hari
        "weight": 0.09,
    },
    "sebaran": {
        "type": "categorical",
        "domain": ["lokal_terbatas", "simetris_bilateral", "menyebar_meluas",
                   "mengikuti_garis_saraf_dermatom", "anular_melingkar"],
        "weight": 0.10,
    },
    "demam": {
        "type": "binary",
        "domain": [0, 1],
        "weight": 0.04,
    },
    "riwayat_kontak_alergen": {
        "type": "binary",
        "domain": [0, 1],
        "weight": 0.05,
    },
    "riwayat_keluarga_atopi": {
        "type": "binary",
        "domain": [0, 1],
        "weight": 0.03,
    },
}

ATTRIBUTE_ORDER = list(ATTRIBUTES.keys())

# Pastikan total bobot = 1.0 (dinormalisasi otomatis saat dipakai, tapi
# secara desain sudah dibuat berjumlah 1.0 untuk transparansi laporan)
_TOTAL_WEIGHT = sum(a["weight"] for a in ATTRIBUTES.values())
assert abs(_TOTAL_WEIGHT - 1.0) < 1e-6, f"Total bobot atribut harus 1.0, didapat {_TOTAL_WEIGHT}"


# ---------------------------------------------------------------------------
# 2. DAFTAR KELAS PENYAKIT
# ---------------------------------------------------------------------------
DISEASE_CLASSES = [
    "Dermatitis Atopik",
    "Psoriasis",
    "Tinea (Dermatofitosis)",
    "Skabies",
    "Dermatitis Kontak",
    "Urtikaria",
    "Akne Vulgaris",
    "Herpes Zoster",
    "Vitiligo",
    "Folikulitis",
]

# ---------------------------------------------------------------------------
# 3. PROFIL GEJALA KHAS (PROTOTIPE) PER PENYAKIT
# ---------------------------------------------------------------------------
# Setiap entri berisi distribusi probabilitas nilai untuk tiap atribut
# kategorikal/ordinal/binary, dan rentang (min, max, mean, std) untuk atribut
# numerik. Distribusi ini dipakai generate_dataset.py untuk membangkitkan
# kasus sintetis yang realistis namun dengan variasi alami (noise) sehingga
# antar kelas tidak 100% terpisah sempurna -- merefleksikan tumpang tindih
# gejala yang memang terjadi pada kasus dermatologi nyata.

DISEASE_PROFILES = {
    "Dermatitis Atopik": {
        "lokasi_lesi": {"lipatan_kulit": 0.45, "wajah": 0.25, "tangan_kaki": 0.15,
                         "badan": 0.10, "seluruh_tubuh": 0.05},
        "jenis_lesi_primer": {"papula": 0.40, "plak": 0.30, "skuama": 0.20, "vesikel": 0.10},
        "warna_lesi": {"merah": 0.55, "merah_kecoklatan": 0.30, "normal_skin_tone": 0.15},
        "gatal": {"berat": 0.55, "sedang": 0.30, "ringan": 0.13, "tidak_ada": 0.02},
        "nyeri": {0: 0.85, 1: 0.15},
        "durasi_keluhan_hari": {"mean": 60, "std": 45, "min": 3, "max": 365},
        "sebaran": {"simetris_bilateral": 0.55, "lokal_terbatas": 0.30, "menyebar_meluas": 0.15},
        "demam": {0: 0.95, 1: 0.05},
        "riwayat_kontak_alergen": {0: 0.55, 1: 0.45},
        "riwayat_keluarga_atopi": {0: 0.30, 1: 0.70},
    },
    "Psoriasis": {
        "lokasi_lesi": {"kulit_kepala": 0.30, "tangan_kaki": 0.25, "punggung": 0.20,
                         "badan": 0.15, "wajah": 0.10},
        "jenis_lesi_primer": {"plak": 0.65, "skuama": 0.30, "papula": 0.05},
        "warna_lesi": {"merah_keperakan": 0.70, "merah": 0.25, "merah_kecoklatan": 0.05},
        "gatal": {"sedang": 0.40, "ringan": 0.30, "berat": 0.20, "tidak_ada": 0.10},
        "nyeri": {0: 0.75, 1: 0.25},
        "durasi_keluhan_hari": {"mean": 180, "std": 90, "min": 14, "max": 365},
        "sebaran": {"simetris_bilateral": 0.60, "lokal_terbatas": 0.25, "menyebar_meluas": 0.15},
        "demam": {0: 0.97, 1: 0.03},
        "riwayat_kontak_alergen": {0: 0.85, 1: 0.15},
        "riwayat_keluarga_atopi": {0: 0.55, 1: 0.45},
    },
    "Tinea (Dermatofitosis)": {
        "lokasi_lesi": {"sela_jari": 0.25, "lipatan_kulit": 0.25, "badan": 0.20,
                         "kulit_kepala": 0.15, "tangan_kaki": 0.15},
        "jenis_lesi_primer": {"makula": 0.40, "papula": 0.25, "skuama": 0.30, "plak": 0.05},
        "warna_lesi": {"merah": 0.45, "merah_kecoklatan": 0.35, "coklat_kehitaman": 0.20},
        "gatal": {"sedang": 0.45, "berat": 0.30, "ringan": 0.20, "tidak_ada": 0.05},
        "nyeri": {0: 0.90, 1: 0.10},
        "durasi_keluhan_hari": {"mean": 21, "std": 14, "min": 3, "max": 120},
        "sebaran": {"anular_melingkar": 0.55, "lokal_terbatas": 0.30, "menyebar_meluas": 0.15},
        "demam": {0: 0.96, 1: 0.04},
        "riwayat_kontak_alergen": {0: 0.80, 1: 0.20},
        "riwayat_keluarga_atopi": {0: 0.85, 1: 0.15},
    },
    "Skabies": {
        "lokasi_lesi": {"sela_jari": 0.40, "lipatan_kulit": 0.30, "area_genital": 0.15,
                         "tangan_kaki": 0.15},
        "jenis_lesi_primer": {"papula": 0.55, "vesikel": 0.30, "pustula": 0.15},
        "warna_lesi": {"merah": 0.60, "merah_kecoklatan": 0.30, "normal_skin_tone": 0.10},
        "gatal": {"berat": 0.70, "sedang": 0.25, "ringan": 0.05},
        "nyeri": {0: 0.88, 1: 0.12},
        "durasi_keluhan_hari": {"mean": 18, "std": 12, "min": 3, "max": 90},
        "sebaran": {"menyebar_meluas": 0.45, "simetris_bilateral": 0.35, "lokal_terbatas": 0.20},
        "demam": {0: 0.93, 1: 0.07},
        "riwayat_kontak_alergen": {0: 0.70, 1: 0.30},
        "riwayat_keluarga_atopi": {0: 0.90, 1: 0.10},
    },
    "Dermatitis Kontak": {
        "lokasi_lesi": {"tangan_kaki": 0.35, "wajah": 0.20, "badan": 0.20,
                         "area_terbuka_terpapar_matahari": 0.15, "lipatan_kulit": 0.10},
        "jenis_lesi_primer": {"makula": 0.30, "papula": 0.30, "vesikel": 0.25, "plak": 0.15},
        "warna_lesi": {"merah": 0.70, "merah_kecoklatan": 0.20, "normal_skin_tone": 0.10},
        "gatal": {"sedang": 0.40, "berat": 0.35, "ringan": 0.20, "tidak_ada": 0.05},
        "nyeri": {0: 0.70, 1: 0.30},
        "durasi_keluhan_hari": {"mean": 7, "std": 6, "min": 1, "max": 60},
        "sebaran": {"lokal_terbatas": 0.65, "menyebar_meluas": 0.20, "simetris_bilateral": 0.15},
        "demam": {0: 0.97, 1: 0.03},
        "riwayat_kontak_alergen": {0: 0.10, 1: 0.90},
        "riwayat_keluarga_atopi": {0: 0.70, 1: 0.30},
    },
    "Urtikaria": {
        "lokasi_lesi": {"badan": 0.30, "seluruh_tubuh": 0.25, "tangan_kaki": 0.20,
                         "wajah": 0.15, "punggung": 0.10},
        "jenis_lesi_primer": {"plak": 0.55, "papula": 0.35, "makula": 0.10},
        "warna_lesi": {"merah": 0.75, "normal_skin_tone": 0.15, "merah_kecoklatan": 0.10},
        "gatal": {"berat": 0.60, "sedang": 0.35, "ringan": 0.05},
        "nyeri": {0: 0.92, 1: 0.08},
        "durasi_keluhan_hari": {"mean": 4, "std": 4, "min": 1, "max": 45},
        "sebaran": {"menyebar_meluas": 0.55, "simetris_bilateral": 0.30, "lokal_terbatas": 0.15},
        "demam": {0: 0.90, 1: 0.10},
        "riwayat_kontak_alergen": {0: 0.40, 1: 0.60},
        "riwayat_keluarga_atopi": {0: 0.60, 1: 0.40},
    },
    "Akne Vulgaris": {
        "lokasi_lesi": {"wajah": 0.55, "dada": 0.20, "punggung": 0.25},
        "jenis_lesi_primer": {"komedo": 0.35, "papula": 0.25, "pustula": 0.30, "nodul": 0.10},
        "warna_lesi": {"merah": 0.55, "normal_skin_tone": 0.30, "merah_kecoklatan": 0.15},
        "gatal": {"tidak_ada": 0.55, "ringan": 0.35, "sedang": 0.10},
        "nyeri": {0: 0.55, 1: 0.45},
        "durasi_keluhan_hari": {"mean": 120, "std": 90, "min": 14, "max": 365},
        "sebaran": {"lokal_terbatas": 0.60, "simetris_bilateral": 0.30, "menyebar_meluas": 0.10},
        "demam": {0: 0.99, 1: 0.01},
        "riwayat_kontak_alergen": {0: 0.85, 1: 0.15},
        "riwayat_keluarga_atopi": {0: 0.75, 1: 0.25},
    },
    "Herpes Zoster": {
        "lokasi_lesi": {"badan": 0.35, "punggung": 0.25, "wajah": 0.20, "dada": 0.20},
        "jenis_lesi_primer": {"vesikel": 0.65, "bula": 0.15, "pustula": 0.20},
        "warna_lesi": {"merah": 0.65, "merah_kecoklatan": 0.25, "normal_skin_tone": 0.10},
        "gatal": {"ringan": 0.30, "sedang": 0.30, "tidak_ada": 0.20, "berat": 0.20},
        "nyeri": {0: 0.10, 1: 0.90},
        "durasi_keluhan_hari": {"mean": 10, "std": 6, "min": 2, "max": 30},
        "sebaran": {"mengikuti_garis_saraf_dermatom": 0.80, "lokal_terbatas": 0.20},
        "demam": {0: 0.55, 1: 0.45},
        "riwayat_kontak_alergen": {0: 0.95, 1: 0.05},
        "riwayat_keluarga_atopi": {0: 0.90, 1: 0.10},
    },
    "Vitiligo": {
        "lokasi_lesi": {"wajah": 0.30, "tangan_kaki": 0.30, "area_genital": 0.10,
                         "badan": 0.20, "seluruh_tubuh": 0.10},
        "jenis_lesi_primer": {"makula": 0.95, "papula": 0.05},
        "warna_lesi": {"putih_hipopigmentasi": 0.95, "normal_skin_tone": 0.05},
        "gatal": {"tidak_ada": 0.80, "ringan": 0.20},
        "nyeri": {0: 0.98, 1: 0.02},
        "durasi_keluhan_hari": {"mean": 240, "std": 100, "min": 30, "max": 365},
        "sebaran": {"simetris_bilateral": 0.50, "lokal_terbatas": 0.35, "menyebar_meluas": 0.15},
        "demam": {0: 1.0, 1: 0.0},
        "riwayat_kontak_alergen": {0: 0.95, 1: 0.05},
        "riwayat_keluarga_atopi": {0: 0.65, 1: 0.35},
    },
    "Folikulitis": {
        "lokasi_lesi": {"kulit_kepala": 0.20, "badan": 0.25, "punggung": 0.20,
                         "tangan_kaki": 0.20, "area_genital": 0.15},
        "jenis_lesi_primer": {"pustula": 0.55, "papula": 0.35, "nodul": 0.10},
        "warna_lesi": {"merah": 0.80, "merah_kecoklatan": 0.20},
        "gatal": {"ringan": 0.40, "sedang": 0.35, "tidak_ada": 0.15, "berat": 0.10},
        "nyeri": {0: 0.45, 1: 0.55},
        "durasi_keluhan_hari": {"mean": 9, "std": 7, "min": 1, "max": 60},
        "sebaran": {"lokal_terbatas": 0.65, "menyebar_meluas": 0.25, "simetris_bilateral": 0.10},
        "demam": {0: 0.92, 1: 0.08},
        "riwayat_kontak_alergen": {0: 0.90, 1: 0.10},
        "riwayat_keluarga_atopi": {0: 0.92, 1: 0.08},
    },
}

# Validasi: pastikan semua kelas pada DISEASE_CLASSES punya profil
for d in DISEASE_CLASSES:
    assert d in DISEASE_PROFILES, f"Profil untuk {d} belum didefinisikan"
