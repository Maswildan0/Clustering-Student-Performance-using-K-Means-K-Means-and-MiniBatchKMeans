import random
import pandas as pd

def generate_dummy_data(jumlah_baris=1000, jumlah_siswa=500):
    # Generate 500 nama siswa otomatis
    nama_siswa = [f"Siswa{i:03d}" for i in range(1, jumlah_siswa + 1)]

    # Generate ID tetap untuk setiap siswa
    ids = {nama: 1000 + i for i, nama in enumerate(nama_siswa)}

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

    for _ in range(jumlah_baris):
        nama = random.choice(nama_siswa)
        id_siswa = ids[nama]
        kode = random.choice(list(mapping_tugas.keys()))

        # 50% nilai atas median (50-100), 50% nilai bawah (0-49)
        def generate_nilai():
            if random.random() < 0.5:
                return random.randint(0, 49)
            else:
                return random.randint(50, 100)

        nilai_linear = generate_nilai()
        nilai_incremental = generate_nilai()
        nilai_exponential = generate_nilai()

        waktu_pengerjaan = random.randint(1800, 4500)
        frekuensi = random.randint(1, 10)
        benar = random.randint(0, 30)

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


# Contoh pemakaian
df = generate_dummy_data(900, 500)
print(df.head())

df.to_csv("data_dummy2_fixed_id.csv", index=False)
