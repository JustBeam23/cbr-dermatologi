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
    "riwayat_keluarga_atopi": 0,
}

hasil = diagnose(query_baru, case_base, k=5)
print(hasil["proposed_diagnosis"])
print(hasil["confidence"])