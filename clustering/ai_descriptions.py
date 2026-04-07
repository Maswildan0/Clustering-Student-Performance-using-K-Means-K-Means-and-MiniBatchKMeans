from decouple import config
import os
import google.generativeai as genai
from django.conf import settings

def convert_seconds_to_time(seconds):
    """
    Konversi detik ke format jam:menit:detik yang readable
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours} jam {minutes} menit"
    elif minutes > 0:
        return f"{minutes} menit {secs} detik"
    else:
        return f"{secs} detik"


def generate_fallback_description(cluster_id, total_siswa, performa,
                                  avg_linear, avg_incremental, avg_exponential,
                                  avg_time_formatted, avg_frequency,
                                  kelebihan_1, kelebihan_2, kekurangan):
    """
    Fallback manual jika AI gagal
    """
    return (
        f"Cluster {cluster_id} terdiri dari {total_siswa} siswa dengan tingkat performa {performa}. "
        f"Secara akademis, kelompok ini menunjukkan rata-rata nilai linear {avg_linear:.0f}, "
        f"incremental {avg_incremental:.0f}, dan exponential {avg_exponential:.0f}. "
        f"Dari segi waktu pengerjaan, siswa dalam cluster ini rata-rata menghabiskan {avg_time_formatted} "
        f"dengan frekuensi menjawab sebanyak {avg_frequency:.0f} kali. "
        f"Analisis mendalam terhadap penguasaan materi menunjukkan bahwa siswa memiliki "
        f"kelebihan signifikan pada materi {kelebihan_1} dan {kelebihan_2}. "
        f"Namun demikian, terdapat area yang memerlukan perhatian khusus yaitu pada "
        f"materi {kekurangan} yang menunjukkan masih perlunya penguatan pemahaman konsep."
    )


def generate_cluster_description_ai(cluster_stats, cluster_id, total_siswa):
    """
    Menghasilkan deskripsi naratif cluster 100% menggunakan Gemini AI
    """
    
    # Ekstraksi data dari cluster_stats
    avg_linear = cluster_stats.get('nilai_linear', 0)
    avg_incremental = cluster_stats.get('nilai_incremental', 0)
    avg_exponential = cluster_stats.get('nilai_exponential', 0)
    avg_time_seconds = cluster_stats.get('waktu_pengerjaan', 0)
    avg_frequency = cluster_stats.get('frekuensi_jawab', 0)
    
    # Konversi waktu ke format yang readable
    avg_time_formatted = convert_seconds_to_time(avg_time_seconds)
    
    # Data transaksi soal
    transaction_cols = {
        'pembayaran_biaya_di_muka': 'Pembayaran Biaya di Muka',
        'penerimaan_piutang_usaha': 'Penerimaan Piutang Usaha',
        'pembelian_perlengkapan': 'Pembelian Perlengkapan',
        'pembayaran_utang_usaha': 'Pembayaran Utang Usaha',
        'pendapatan_diterima_di_muka': 'Pendapatan Diterima di Muka',
        'pembayaran_beban_operasional': 'Pembayaran Beban Operasional',
        'utang_beban': 'Utang Beban'
    }
    
    trans_summary = {}
    for key, name in transaction_cols.items():
        trans_summary[name] = round(cluster_stats.get(key, 0), 2)
    
    # Identifikasi kelebihan dan kekurangan otomatis
    sorted_trans = sorted(trans_summary.items(), key=lambda x: x[1], reverse=True)
    kelebihan_1_nama = sorted_trans[0][0]
    kelebihan_1_skor = sorted_trans[0][1]
    kelebihan_2_nama = sorted_trans[1][0]
    kelebihan_2_skor = sorted_trans[1][1]
    kekurangan_nama = sorted_trans[-1][0]
    kekurangan_skor = sorted_trans[-1][1]
    
    # Kategorisasi performa
    avg_nilai = (avg_linear + avg_incremental + avg_exponential) / 3
    if avg_nilai >= 90:
        performa = "sangat tinggi"
    elif avg_nilai >= 80:
        performa = "tinggi"
    elif avg_nilai >= 70:
        performa = "sedang"
    else:
        performa = "rendah"
    
    # Prompt yang SANGAT SPESIFIK untuk menghindari output terpotong
    prompt = f"""Tulis deskripsi analisis clustering siswa dalam SATU PARAGRAF LENGKAP menggunakan.

DATA CLUSTER:
- Cluster ID: {cluster_id}
- Jumlah siswa: {total_siswa}
- Performa: {performa}
- Nilai Linear: {avg_linear:.0f}
- Nilai Incremental: {avg_incremental:.0f}
- Nilai Exponential: {avg_exponential:.0f}
- Waktu pengerjaan: {avg_time_formatted}
- Frekuensi jawab: {avg_frequency:.0f} kali
- Materi terkuat #1: {kelebihan_1_nama} (skor {kelebihan_1_skor:.1f}/3)
- Materi terkuat #2: {kelebihan_2_nama} (skor {kelebihan_2_skor:.1f}/3)
- Materi terlemah: {kekurangan_nama} (skor {kekurangan_skor:.1f}/3)

FORMAT OUTPUT (WAJIB IKUTI):
Tulis SATU paragraf lengkap (200-250 kata) dalam Bahasa Indonesia formal yang mencakup SEMUA poin berikut secara BERURUTAN:

1. Pembukaan: "Cluster {cluster_id} terdiri dari {total_siswa} siswa dengan tingkat performa {performa}."
2. Nilai akademis: Sebutkan ketiga nilai (linear, incremental, exponential)
3. Perilaku belajar: Waktu pengerjaan dan frekuensi jawab
4. Analisis kelebihan: Sebutkan kedua materi terkuat dengan skornya
5. Analisis kekurangan: Sebutkan materi terlemah dengan skornya
6. Penutup: Kesimpulan singkat tentang karakteristik cluster

ATURAN PENTING:
- Tulis dalam Bahasa Indonesia formal dan baku
- Gunakan kalimat yang bervariasi dan kohesif
- SATU paragraf utuh tanpa line break
- TIDAK boleh menggunakan bullet points
- HARUS mencakup SEMUA data yang diberikan
- Panjang minimal 200 kata
- Gunakan kata penghubung yang baik
- Tulis sampai SELESAI, jangan putus di tengah

Mulai menulis SEKARANG:"""

    try:
        # Konfigurasi API Key
        genai.configure(api_key=settings.GOOGLE_API_KEY)

        # Gunakan Gemini 2.5 Flash dengan konfigurasi optimal
        model = genai.GenerativeModel(
            "gemini-2.0-flash-exp",  # Model terbaru yang tersedia
            generation_config={
                "temperature": 0.5,  # Balance antara konsistensi dan kreativitas
                "top_p": 0.9,
                "top_k": 40,
                "max_output_tokens": 2048,  # PENTING: Lebih besar untuk output lengkap
                "candidate_count": 1,
                "stop_sequences": None,  # Jangan stop prematur
            }
        )

        # Generate dengan prompt yang sudah dibuat
        print(f"🔄 Generating description for Cluster {cluster_id}...")
        response = model.generate_content(prompt)
        
        # Cek apakah ada response
        if not response or not hasattr(response, 'text') or not response.text:
            print(f"⚠️  Empty response for Cluster {cluster_id}")
            print(f"   Response object: {response}")
            if hasattr(response, 'prompt_feedback'):
                print(f"   Prompt feedback: {response.prompt_feedback}")
            
            return generate_fallback_description(
                cluster_id, total_siswa, performa,
                avg_linear, avg_incremental, avg_exponential,
                avg_time_formatted, avg_frequency,
                f"{kelebihan_1_nama} ({kelebihan_1_skor:.1f}/3)",
                f"{kelebihan_2_nama} ({kelebihan_2_skor:.1f}/3)",
                f"{kekurangan_nama} ({kekurangan_skor:.1f}/3)"
            )
        
        generated_text = response.text.strip()
        
        # Debug print
        print(f"✓ AI Response for Cluster {cluster_id}: {len(generated_text)} characters")
        print(f"   First 100 chars: {generated_text[:100]}...")
        
        # Validasi panjang response
        if len(generated_text) < 150:
            print(f"⚠️  Response too short ({len(generated_text)} chars)")
            print(f"   Full response: {generated_text}")
            print(f"   Using fallback description")
            
            return generate_fallback_description(
                cluster_id, total_siswa, performa,
                avg_linear, avg_incremental, avg_exponential,
                avg_time_formatted, avg_frequency,
                f"{kelebihan_1_nama} ({kelebihan_1_skor:.1f}/3)",
                f"{kelebihan_2_nama} ({kelebihan_2_skor:.1f}/3)",
                f"{kekurangan_nama} ({kekurangan_skor:.1f}/3)"
            )
        
        # RETURN hasil dari AI
        return generated_text
    
    except Exception as e:
        print(f"✗ AI Generation Error for Cluster {cluster_id}: {e}")
        print(f"   Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()
        
        # Gunakan fallback jika error
        return generate_fallback_description(
            cluster_id, total_siswa, performa,
            avg_linear, avg_incremental, avg_exponential,
            avg_time_formatted, avg_frequency,
            f"{kelebihan_1_nama} ({kelebihan_1_skor:.1f}/3)",
            f"{kelebihan_2_nama} ({kelebihan_2_skor:.1f}/3)",
            f"{kekurangan_nama} ({kekurangan_skor:.1f}/3)"
        )


def generate_cluster_descriptions_with_ai(cluster_stats_dict, agg_df):
    """
    Generate deskripsi untuk semua cluster menggunakan AI
    
    Args:
        cluster_stats_dict: Dictionary dari calculate_cluster_statistics()
        agg_df: DataFrame agregat siswa
    
    Returns:
        Dictionary {cluster_id: deskripsi_naratif}
    """
    descriptions = {}
    
    print("\n" + "="*70)
    print("🤖 GENERATING AI DESCRIPTIONS WITH GEMINI 2.5 FLASH")
    print("="*70)
    
    for cluster_id, stats in cluster_stats_dict.items():
        total_siswa = stats.get('count', 0)
        print(f"\n📊 Processing Cluster {cluster_id} ({total_siswa} students)...")
        
        description = generate_cluster_description_ai(stats, cluster_id, total_siswa)
        
        # Convert numpy int ke Python int untuk compatibility
        descriptions[int(cluster_id)] = description
        
        if description and len(description) > 100:
            print(f"   ✅ Success! Generated {len(description)} characters")
        else:
            print(f"   ⚠️  Used fallback description")
    
    print("\n" + "="*70)
    print(f"✓ Completed: {len(descriptions)} cluster descriptions generated")
    print("="*70 + "\n")
    
    return descriptions