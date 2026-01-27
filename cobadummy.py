import random
import pandas as pd

def generate_dummy_data(jumlah_baris=100, jumlah_siswa=100):
    # Daftar nama siswa
    # Generate 500 nama siswa otomatis
    nama_siswa = [f"Siswa{i:03d}" for i in range(1, jumlah_siswa + 1)]

    # Generate fixed ID untuk setiap siswa
    ids = {nama: random.randint(1000, 1999) for nama in nama_siswa}

    # Mapping kode tugas ke konsep akuntansi
    mapping_tugas = {
        "TGS01": "Persamaan Dasar Akuntansi",
        "TGS02": "Bukti Transaksi",
        "TGS03": "Klasifikasi Akun",
        "TGS04": "Jurnal Umum",
        "TGS05": "Buku Besar",
        "TGS06": "Neraca Saldo",
        "TGS07": "Penyesuaian (AJP)",
        "TGS08": "Laporan Keuangan"
    }

    data = []

    # Generate data dummy
    for _ in range(jumlah_baris):
        nama = random.choice(nama_siswa)
        id_siswa = ids[nama]
        kode = random.choice(list(mapping_tugas.keys()))

        nilai_linear = random.randint(50, 100)
        nilai_incremental = random.randint(50, 100)
        nilai_exponential = random.randint(50, 100)
        waktu_pengerjaan = random.randint(1800, 4500)  # dalam detik

        frekuensi = random.randint(1, 10)
        benar = random.randint(15, 30)

        label = mapping_tugas[kode]

        data.append({
            "id_siswa": id_siswa,
            "nama": nama,
            "kode_tugas": kode,
            "nilai_linear": nilai_linear,
            "nilai_incremental": nilai_incremental,
            "nilai_exponential": nilai_exponential,
            "waktu_pengerjaan": waktu_pengerjaan,
            "frekuensi_jawab": frekuensi,
            "jawab_benar": benar,
            "label_konsep": label
        })

    return pd.DataFrame(data)

# Contoh pemakaian:
df = generate_dummy_data(100)
print(df.head())

# Kalau mau simpan ke CSV:
df.to_csv("data_dummy_fixed_id.csv", index=False)
