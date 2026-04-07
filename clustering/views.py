import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import json
from pathlib import Path

from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
from django.db import connections

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score, 
    davies_bouldin_score, 
    calinski_harabasz_score
)
from sentence_transformers import SentenceTransformer
from pathlib import Path
from .ai_descriptions import generate_cluster_descriptions_with_ai
from django.views.decorators.csrf import csrf_exempt

@csrf_exempt
def api_cluster_detail(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)

    try:
        body = json.loads(request.body)

        method_name = body.get('method', 'kmeans_++')
        n_clusters = int(body.get('n_clusters', 3))

        # ==== PIPELINE SAMA PERSIS ====
        df = load_data()
        agg_df = aggregate_student_data(df)
        normalized_df, scaler, feature_cols = normalize_features(
            agg_df, exclude_transactions=True
        )

        X = normalized_df[feature_cols].values

        if method_name == 'kmeans':
            model = KMeans(n_clusters=n_clusters, init='random', n_init=10)
        elif method_name == 'kmeans_++':
            model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10)
        elif method_name == 'minibatchkmeans':
            model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=64)
        else:
            return JsonResponse({'error': 'Unknown method'}, status=400)

        labels = model.fit_predict(X)
        agg_df['cluster'] = labels

        # === DESKRIPSI CLUSTER (AI) ===
        cluster_stats = calculate_cluster_statistics(
            agg_df, labels, feature_cols
        )
        cluster_descriptions = generate_cluster_descriptions_with_ai(
            cluster_stats, agg_df
        )

        # === DETAIL SISWA PER CLUSTER ===
        clusters = []

        for cluster_id in sorted(agg_df['cluster'].unique()):
            cluster_students = agg_df[agg_df['cluster'] == cluster_id]

            students = []
            for _, row in cluster_students.iterrows():
                students.append({
                    'id_siswa': row['id_siswa'],
                    'nama_siswa': row['nama_siswa'],
                    'nilai_rata_rata': round(
                        (row['nilai_linear'] +
                         row['nilai_incremental'] +
                         row['nilai_exponential']) / 3, 2
                    ),
                    'waktu_pengerjaan': int(row['waktu_pengerjaan']),
                    'frekuensi_jawab': int(row['frekuensi_jawab'])
                })

            clusters.append({
                'cluster_id': int(cluster_id),
                'description': cluster_descriptions.get(
                    cluster_id, 'No description'
                ),
                'count': len(students),
                'students': students
            })

        return JsonResponse({
            'method': method_name,
            'n_clusters': n_clusters,
            'clusters': clusters
        })

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
    
def load_mysql_data():
    """
    Mengambil data dari MySQL database 'edudummy' dengan JOIN antar tabel.

    Alur Relasi:
    ─────────────────────────────────────────────────────────────────
    data_rekap_tugas_siswa (r)          ← Tabel utama: nilai, waktu, frekuensi
        │
        ├─► JOIN data_pelajar (p)       ← ON r.kode_siswa = p.kode_siswa
        │       → mengambil: nama_siswa
        │
        └─► LEFT JOIN data_jawaban_tugas_siswa (j)
                ON j.kode_siswa = r.kode_siswa
                AND j.kode_tugas = r.kode_tugas
                    │
                    └─► LEFT JOIN data_validasi_tugas_siswa (v)
                            ON v.kode_jawaban_siswa = j.kode_jawaban_siswa
                            → mengambil: kode_transaksi, evaluasi, validasi
    ─────────────────────────────────────────────────────────────────

    Satu siswa+tugas bisa punya banyak jawaban & validasi,
    sehingga transaction_cols di-aggregate sebagai JSON array per baris.
    """

    # --- STEP 1: Ambil data utama + nama siswa ---
    # Relasi: data_pelajar.nomor_induk_siswa = data_rekap_tugas_siswa.kode_siswa
    sql_main = """
        SELECT
            r.kode_siswa        AS id_siswa,
            p.nama               AS nama_siswa,
            r.kode_tugas,
            r.linear            AS nilai_linear,
            r.incremental       AS nilai_incremental,
            r.exponential       AS nilai_exponential,
            r.frekuensi_jawab,
            r.waktu             AS waktu_pengerjaan
        FROM data_rekap_tugas_siswa r
        INNER JOIN data_pelajar p
            ON r.kode_siswa = p.nomor_induk_siswa
        ORDER BY r.kode_siswa, r.kode_tugas
    """

    # --- STEP 2: Ambil transaction_cols (validasi jawaban) ---
    # Relasi: jawaban.kode_jawaban_siswa = validasi.kode_jawaban_siswa
    # Tabel validasi tidak punya kolom 'validasi', gunakan 'evaluasi' saja
    sql_transactions = """
        SELECT
            j.kode_siswa        AS id_siswa,
            j.kode_tugas,
            v.kode_transaksi,
            v.evaluasi
        FROM data_jawaban_tugas_siswa j
        INNER JOIN data_validasi_tugas_siswa v
            ON v.kode_jawaban_siswa = j.kode_jawaban_siswa
        ORDER BY j.kode_siswa, j.kode_tugas, v.kode_transaksi
    """

    try:
        with connections['edudummy'].cursor() as cursor:
            # Eksekusi query utama
            cursor.execute(sql_main)
            main_columns = [col[0] for col in cursor.description]
            main_rows = cursor.fetchall()

            # Eksekusi query transaksi
            cursor.execute(sql_transactions)
            trans_rows = cursor.fetchall()

        # --- STEP 3: Bangun DataFrame utama ---
        df = pd.DataFrame(main_rows, columns=main_columns)

        if df.empty:
            raise RuntimeError("Tidak ada data di tabel data_rekap_tugas_siswa")

        # --- STEP 4: Bangun lookup transaksi per (id_siswa, kode_tugas) ---
        trans_lookup = {}
        for row in trans_rows:
            id_siswa, kode_tugas, kode_transaksi, evaluasi = row
            key = (id_siswa, kode_tugas)
            if key not in trans_lookup:
                trans_lookup[key] = []
            trans_lookup[key].append({
                'kode_transaksi': kode_transaksi,
                'evaluasi': evaluasi,
            })

        # --- STEP 5: Gabungkan transaction_cols ke DataFrame ---
        df['transaction_cols'] = df.apply(
            lambda r: trans_lookup.get((r['id_siswa'], r['kode_tugas']), []),
            axis=1
        )

        # --- STEP 6: Hitung skor per transaksi dari validasi ---
        # Setiap kode_transaksi unik menjadi kolom, nilainya 0-3
        # berdasarkan evaluasi: benar=1 poin per jawaban (max 3 attempt)
        all_trx_codes = set()
        for entries in trans_lookup.values():
            for e in entries:
                all_trx_codes.add(e['kode_transaksi'])

        transaction_score_cols = sorted(all_trx_codes)

        for trx_code in transaction_score_cols:
            df[trx_code] = df['transaction_cols'].apply(
                lambda entries: sum(
                    1 for e in entries
                    if e['kode_transaksi'] == trx_code
                    and str(e['evaluasi']).lower() in ('benar', '1', 'true')
                )
            ).clip(0, 3)

        # --- STEP 7: Cleaning & validasi numerik ---
        numeric_cols = [
            'nilai_linear', 'nilai_incremental', 'nilai_exponential',
            'waktu_pengerjaan', 'frekuensi_jawab',
        ] + transaction_score_cols

        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

        df['waktu_pengerjaan'] = df['waktu_pengerjaan'].clip(1800, 3600)

        for col in transaction_score_cols:
            df[col] = df[col].clip(0, 3)

        return df

    except Exception as e:
        raise RuntimeError(f"Failed to load MySQL data: {str(e)}")


def load_csv_data(csv_path='data_asli2.csv'):
    """Fallback: load dari CSV jika MySQL tidak tersedia."""

    required_columns = [
        'id_siswa',
        'nama_siswa',
        'kode_tugas',
        'nilai_linear',
        'nilai_incremental',
        'nilai_exponential',
        'frekuensi_jawab',
        'waktu_pengerjaan',
        'pembayaran_biaya_di_muka', 'penerimaan_piutang_usaha',
        'pembelian_perlengkapan', 'pembayaran_utang_usaha',
        'pendapatan_diterima_di_muka', 'pembayaran_beban_operasional',
        'utang_beban'
    ]

    try:
        if not Path(csv_path).is_absolute():
            csv_path = Path(settings.BASE_DIR) / csv_path

        df = pd.read_csv(csv_path)

        missing_cols = set(required_columns) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")


        numeric_cols = [
            'nilai_linear', 'nilai_incremental', 'nilai_exponential',
            'waktu_pengerjaan', 'frekuensi_jawab',
            'pembayaran_biaya_di_muka', 'penerimaan_piutang_usaha',
            'pembelian_perlengkapan', 'pembayaran_utang_usaha',
            'pendapatan_diterima_di_muka', 'pembayaran_beban_operasional',
            'utang_beban'
        ]
        df[numeric_cols] = df[numeric_cols].fillna(0)


        df['waktu_pengerjaan'] = df['waktu_pengerjaan'].clip(1800, 3600)


        transaction_cols = [
            'pembayaran_biaya_di_muka', 'penerimaan_piutang_usaha',
            'pembelian_perlengkapan', 'pembayaran_utang_usaha',
            'pendapatan_diterima_di_muka', 'pembayaran_beban_operasional',
            'utang_beban'
        ]
        for col in transaction_cols:
            df[col] = df[col].clip(0, 3)

        return df

    except Exception as e:
        raise RuntimeError(f"Failed to load CSV: {str(e)}")


def load_data():
    """
    Smart loader: coba MySQL dulu, fallback ke CSV.
    Gunakan fungsi ini sebagai pengganti load_csv_data() di semua view.
    """
    try:
        return load_mysql_data()
    except Exception:
        return load_csv_data()


def aggregate_student_data(df):
    # Kolom dasar yang selalu ada
    agg_dict = {
        'nilai_linear': 'mean',
        'nilai_incremental': 'mean',
        'nilai_exponential': 'mean',
        'waktu_pengerjaan': 'mean',
        'frekuensi_jawab': 'sum',
    }

    # Kolom transaksi: bisa nama panjang (CSV) atau kode TR001 dst (MySQL)
    # Tambahkan secara dinamis hanya kolom yang benar-benar ada di DataFrame
    skip_cols = {'id_siswa', 'nama_siswa', 'kode_tugas', 'transaction_cols',
                 'nilai_linear', 'nilai_incremental', 'nilai_exponential',
                 'waktu_pengerjaan', 'frekuensi_jawab'}
    for col in df.columns:
        if col not in skip_cols and col not in agg_dict:
            agg_dict[col] = 'mean'

    agg_df = df.groupby(['id_siswa', 'nama_siswa'], as_index=False).agg(agg_dict)
    return agg_df


def normalize_features(df,exclude_transactions=False):
    if exclude_transactions:
        feature_cols = [
            'nilai_linear', 'nilai_incremental', 'nilai_exponential',
            'waktu_pengerjaan', 'frekuensi_jawab'
        ]
    else:
        feature_cols = [col for col in df.columns if col not in ['id_siswa', 'nama_siswa']]
    
    scaler = StandardScaler()
    normalized_data = scaler.fit_transform(df[feature_cols])
    
    normalized_df = pd.DataFrame(
        normalized_data, 
        columns=feature_cols,
        index=df.index
    )
    
    normalized_df['id_siswa'] = df['id_siswa'].values
    normalized_df['nama_siswa'] = df['nama_siswa'].values
    
    return normalized_df, scaler, feature_cols

def dunn_index(X, labels):
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters < 2:
        return 0.0
    
    min_inter_dist = float('inf')
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            cluster_i = X[labels == unique_labels[i]]
            cluster_j = X[labels == unique_labels[j]]
            
            for point_i in cluster_i:
                for point_j in cluster_j:
                    dist = np.linalg.norm(point_i - point_j)
                    min_inter_dist = min(min_inter_dist, dist)
    
    max_intra_dist = 0.0
    for i in range(n_clusters):
        cluster = X[labels == unique_labels[i]]
        if len(cluster) > 1:
            for p1 in cluster:
                for p2 in cluster:
                    dist = np.linalg.norm(p1 - p2)
                    max_intra_dist = max(max_intra_dist, dist)
    
    if max_intra_dist == 0:
        return 0.0
    
    return min_inter_dist / max_intra_dist


def calculate_metrics(X, labels, model=None):
    n_clusters = len(np.unique(labels))
    metrics = {}
    
    if n_clusters > 1 and len(X) > n_clusters:
        metrics['silhouette'] = silhouette_score(X, labels)
        metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
        metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
        metrics['dunn'] = dunn_index(X, labels)
    else:
        metrics['silhouette'] = 0.0
        metrics['davies_bouldin'] = 999.0
        metrics['calinski_harabasz'] = 0.0
        metrics['dunn'] = 0.0
    
    # if model is not None and hasattr(model, 'inertia_'):
    #     metrics['inertia'] = model.inertia_
    # else:
    #     metrics['inertia'] = 0.0
    
    return metrics




def calculate_composite_score(metrics):
    silhouette = metrics['silhouette']
    davies_bouldin = metrics['davies_bouldin']
    dunn = metrics['dunn']
    calinski = metrics['calinski_harabasz']
    
    db_score = 1 / (1 + davies_bouldin) if davies_bouldin > 0 else 0
    ch_score = calinski / 1000.0
    
    composite = (
        silhouette * 0.25 +
        db_score * 0.25 +
        dunn * 0.25 +
        ch_score * 0.25
    )
    
    return composite

def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.close(fig)
    return img_base64


def create_scatter_plot(X, labels, title="Cluster Visualization"):
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    unique_labels = sorted(set(labels))
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))
    
    for cluster_id, color in zip(unique_labels, colors):
        mask = labels == cluster_id
        ax.scatter(
            X_2d[mask, 0], 
            X_2d[mask, 1], 
            c=[color],
            label=f'Cluster {cluster_id}',
            s=80,
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=11)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    
    plt.tight_layout()
    return fig_to_base64(fig)

def generate_cluster_descriptions(cluster_stats, agg_df, raw_df):

    descriptions = {}
    
    transaction_cols = [
        'pembayaran_biaya_di_muka',
        'penerimaan_piutang_usaha',
        'pembelian_perlengkapan',
        'pembayaran_utang_usaha',
        'pendapatan_diterima_di_muka',
        'pembayaran_beban_operasional',
        'utang_beban'
    ]
    
    transaction_names = {
        'pembayaran_biaya_di_muka': 'Pembayaran Biaya di Muka',
        'penerimaan_piutang_usaha': 'Penerimaan Piutang Usaha',
        'pembelian_perlengkapan': 'Pembelian Perlengkapan',
        'pembayaran_utang_usaha': 'Pembayaran Utang Usaha',
        'pendapatan_diterima_di_muka': 'Pendapatan Diterima di Muka',
        'pembayaran_beban_operasional': 'Pembayaran Beban Operasional',
        'utang_beban': 'Utang Beban'
    }
    
    for cluster_id, stats in cluster_stats.items():
        avg_linear = stats.get('nilai_linear', 0)
        avg_incremental = stats.get('nilai_incremental', 0)
        avg_exponential = stats.get('nilai_exponential', 0)
        avg_time = stats.get('waktu_pengerjaan', 0)
        
        avg_score = (avg_linear + avg_incremental + avg_exponential) / 3
        
        trans_values = {col: stats.get(col, 0) for col in transaction_cols}
        
        sorted_trans = sorted(trans_values.items(), key=lambda x: x[1], reverse=True)
        strongest = sorted_trans[:2]
        weakest = sorted_trans[-2:]

        if avg_score >= 90:
            perf_desc = "nilai sangat tinggi"
            speed_desc = "pengerjaan cepat" if avg_time < 2400 else "pengerjaan standar"
        elif avg_score >= 80:
            perf_desc = "nilai sedang"
            speed_desc = "pengerjaan cukup baik" if avg_time < 2700 else "pengerjaan lambat"
        else:
            perf_desc = "nilai kurang"
            speed_desc = "pengerjaan lambat" if avg_time > 3000 else "pengerjaan cukup"
        
        description = f"Cluster {cluster_id}: {perf_desc}, {speed_desc}. "
        description += f"Rata-rata nilai: {avg_score:.1f}. "

        description += f"Pola transaksi: dominan pada {transaction_names[strongest[0][0]]} ({strongest[0][1]:.1f}/3) "
        description += f"dan {transaction_names[strongest[1][0]]} ({strongest[1][1]:.1f}/3), "
        description += f"lemah pada {transaction_names[weakest[0][0]]} ({weakest[0][1]:.1f}/3)."
        
        descriptions[cluster_id] = description
    
    return descriptions

def calculate_cluster_statistics(df, labels, feature_cols):
    df_copy = df.copy()
    df_copy['cluster'] = labels
    
    cluster_stats = {}
    
    for cluster_id in sorted(df_copy['cluster'].unique()):
        cluster_data = df_copy[df_copy['cluster'] == cluster_id]
        
        stats = {
            'count': len(cluster_data),
            'percentage': len(cluster_data) / len(df_copy) * 100
        }
        
        for col in feature_cols:
            if col in cluster_data.columns:
                stats[col] = cluster_data[col].mean()
        
        transaction_cols = [
            'pembayaran_biaya_di_muka', 'penerimaan_piutang_usaha',
            'pembelian_perlengkapan', 'pembayaran_utang_usaha',
            'pendapatan_diterima_di_muka', 'pembayaran_beban_operasional',
            'utang_beban'
        ]
        
        for col in transaction_cols:
            if col in df.columns:
                stats[col] = df.loc[cluster_data.index, col].mean()
        
        cluster_stats[cluster_id] = stats
    
    return cluster_stats

def index(request):
    try:
        df = load_data()

        agg_df = aggregate_student_data(df)

        # Jumlah siswa yang dianalisis (bisa diatur user)
        total_available = len(agg_df)
        n_students = request.GET.get('n_students', '')
        if n_students and n_students.isdigit():
            n_students = int(n_students)
            n_students = max(10, min(n_students, total_available))
            agg_df = agg_df.sample(n=n_students, random_state=42).reset_index(drop=True)
        else:
            n_students = total_available

        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)

        X = normalized_df[feature_cols].values

        n_clusters = int(request.GET.get('n_clusters', 3))

        kmeans = KMeans(
            n_clusters=n_clusters, 
            init='random', 
            n_init=20,
            max_iter=500,
            random_state=None
        )
        labels_random = kmeans.fit_predict(X)
        metrics_random = calculate_metrics(X, labels_random, kmeans)
        composite_random = calculate_composite_score(metrics_random)
        viz_random = create_scatter_plot(X, labels_random, "KMeans (Random)")

        kmeans_pp = KMeans(
            n_clusters=n_clusters, 
            init='k-means++', 
            n_init=10,
            max_iter=300,
            random_state=None
        )
        labels_pp = kmeans_pp.fit_predict(X)
        metrics_pp = calculate_metrics(X, labels_pp, kmeans_pp)
        composite_pp = calculate_composite_score(metrics_pp)
        viz_pp = create_scatter_plot(X, labels_pp, "kmeans_++")

        mb_kmeans = MiniBatchKMeans(
            n_clusters=n_clusters, 
            init='k-means++',
            batch_size=64,
            max_iter=100,
            n_init=3,
            random_state=None
        )
        labels_mb = mb_kmeans.fit_predict(X)
        metrics_mb = calculate_metrics(X, labels_mb, mb_kmeans)
        composite_mb = calculate_composite_score(metrics_mb)
        viz_mb = create_scatter_plot(X, labels_mb, "MiniBatchKMeans")

        results = {
            'kmeans': {
                'labels': labels_random,
                'metrics': metrics_random,
                'composite_score': composite_random,
                'visualization': viz_random
            },
            'kmeans_++': {
                'labels': labels_pp,
                'metrics': metrics_pp,
                'composite_score': composite_pp,
                'visualization': viz_pp
            },
            'minibatchkmeans': {
                'labels': labels_mb,
                'metrics': metrics_mb,
                'composite_score': composite_mb,
                'visualization': viz_mb
            }
        }
        
        best_method = max(results.keys(), key=lambda k: results[k]['composite_score'])
        
        comparison_data = []
        for method_name, result in results.items():
            comparison_data.append({
                'method': method_name,
                'method_display': method_name.replace('_', ' ').upper(),
                'silhouette': round(result['metrics']['silhouette'], 4),
                'davies_bouldin': round(result['metrics']['davies_bouldin'], 4),
                'dunn': round(result['metrics']['dunn'], 4),
                'calinski_harabasz': round(result['metrics']['calinski_harabasz'], 2),
                # 'inertia': round(result['metrics']['inertia'], 2),
                'composite_score': round(result['composite_score'], 4),
                'visualization': result['visualization']
            })
        
        context = {
            'comparison_data': comparison_data,
            'best_method': best_method,
            'best_method_display': best_method.replace('_', ' ').upper(),
            'n_clusters': n_clusters,
            'n_students': n_students,
            'total_available': total_available,
        }
        
        return render(request, 'clustering/index.html', context)
    
    except Exception as e:
        return render(request, 'clustering/error.html', {'error': str(e)})


def detail_method(request, method_name):
    try:
        df = load_data()
        agg_df = aggregate_student_data(df)
        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
        
        X = normalized_df[feature_cols].values
        n_clusters = int(request.GET.get('n_clusters', 3))

        if method_name == 'kmeans':
            model = KMeans(n_clusters=n_clusters, init='random', n_init=10, random_state=42)
        elif method_name == 'kmeans_++':
            model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
        elif method_name == 'minibatchkmeans':
            model = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=100)
        else:
            raise ValueError(f"Unknown method: {method_name}")
        
        labels = model.fit_predict(X)
        metrics = calculate_metrics(X, labels, model)
        
        agg_df['cluster'] = labels

        cluster_stats = calculate_cluster_statistics(agg_df, labels, feature_cols)
        
        cluster_descriptions = generate_cluster_descriptions_with_ai(cluster_stats, agg_df)
        print("=" * 50)
        print("DEBUG: cluster_descriptions =", cluster_descriptions)
        print("=" * 50)

        viz_scatter = create_scatter_plot(X, labels, f"Method: {method_name}")

        viz_scatter = create_scatter_plot(X, labels, f"Method: {method_name}")

        cluster_details = []
        for cluster_id in sorted(np.unique(labels)):
            cluster_students = agg_df[agg_df['cluster'] == cluster_id]
            
            student_columns = [
                'id_siswa', 'nama_siswa', 
                'nilai_linear', 'nilai_incremental', 'nilai_exponential',
                'waktu_pengerjaan', 'frekuensi_jawab'
            ]
            
            cluster_details.append({
                'cluster_id': cluster_id,
                'count': len(cluster_students),
                'description': cluster_descriptions.get(cluster_id, "No description available"),
                'students': cluster_students[student_columns].to_dict('records')[:10]
            })
        
        context = {
            'method_name': method_name,
            'method_display': method_name.replace('_', ' ').upper(),
            'metrics': metrics,
            'composite_score': calculate_composite_score(metrics),
            'n_clusters': n_clusters,
            'total_data': len(agg_df),
            'visualization': viz_scatter,
            'cluster_details': cluster_details,
            'cluster_descriptions': cluster_descriptions
        }
        
        return render(request, 'clustering/detail.html', context)
    
    except Exception as e:
        return render(request, 'clustering/error.html', {'error': str(e)})


def evaluation(request):
    """
    Halaman Evaluasi Performa Model.

    Menjalankan 3 metode clustering (KMeans, KMeans++, MiniBatchKMeans)
    masing-masing diulang 10 kali dengan K=3 tetap.
    Setiap percobaan menghasilkan 4 metrik, lalu dirata-ratakan per metode.
    Skor akhir ditentukan via normalisasi Min-Max untuk menentukan
    metode mana yang paling unggul secara keseluruhan.
    """
    try:
        # === STEP 1: Load & preprocess data ===
        df = load_data()
        agg_df = aggregate_student_data(df)

        # Ambil parameter jumlah siswa dari query string
        # Default = semua siswa, bisa dibatasi via ?n_students=500
        total_available = len(agg_df)
        n_students = request.GET.get('n_students', '')
        if n_students and n_students.isdigit():
            n_students = int(n_students)
            n_students = max(10, min(n_students, total_available))  # clamp 10..total
            agg_df = agg_df.sample(n=n_students, random_state=42).reset_index(drop=True)
        else:
            n_students = total_available

        normalized_df, scaler, feature_cols = normalize_features(
            agg_df, exclude_transactions=True
        )
        X = normalized_df[feature_cols].values

        n_clusters = 3
        n_repeats = 10  # Setiap metode diulang 10 kali

        # Definisi 3 metode yang akan dibandingkan
        methods = {
            'kmeans': {
                'display': 'K-Means (Random)',
                'description': 'Inisialisasi centroid secara acak',
            },
            'kmeans_++': {
                'display': 'K-Means++',
                'description': 'Inisialisasi centroid cerdas (spread)',
            },
            'minibatchkmeans': {
                'display': 'MiniBatch K-Means',
                'description': 'Varian K-Means untuk data besar',
            },
        }

        # === STEP 2: Looping 10 kali per metode, kumpulkan metrik ===
        #
        # Setiap metode dijalankan 10 kali dengan random_state berbeda
        # agar hasilnya tidak bias oleh satu kali percobaan saja.
        # Keempat metrik dari 10 percobaan kemudian dirata-ratakan.

        all_runs = []        # Semua 30 baris (3 metode × 10 percobaan)
        method_averages = [] # 3 baris rata-rata (1 per metode)

        for method_key, method_info in methods.items():
            run_metrics = []  # Tampung 10 percobaan untuk metode ini

            for i in range(n_repeats):
                # random_state=None → biarkan acak setiap percobaan
                if method_key == 'kmeans':
                    model = KMeans(
                        n_clusters=n_clusters, init='random',
                        n_init=10, max_iter=300, random_state=None
                    )
                elif method_key == 'kmeans_++':
                    model = KMeans(
                        n_clusters=n_clusters, init='k-means++',
                        n_init=10, max_iter=300, random_state=None
                    )
                else:  # minibatchkmeans
                    model = MiniBatchKMeans(
                        n_clusters=n_clusters, batch_size=64,
                        max_iter=100, n_init=3, random_state=None
                    )

                labels = model.fit_predict(X)
                metrics = calculate_metrics(X, labels, model)

                run_data = {
                    'method': method_key,
                    'method_display': method_info['display'],
                    'run': i + 1,
                    'silhouette': metrics['silhouette'],
                    'dunn': metrics['dunn'],
                    'davies_bouldin': metrics['davies_bouldin'],
                    'calinski_harabasz': metrics['calinski_harabasz'],
                }
                all_runs.append(run_data)
                run_metrics.append(metrics)

            # === Rata-ratakan 10 percobaan untuk metode ini ===
            avg = {
                'method': method_key,
                'method_display': method_info['display'],
                'description': method_info['description'],
                'silhouette': np.mean([m['silhouette'] for m in run_metrics]),
                'dunn': np.mean([m['dunn'] for m in run_metrics]),
                'davies_bouldin': np.mean([m['davies_bouldin'] for m in run_metrics]),
                'calinski_harabasz': np.mean([m['calinski_harabasz'] for m in run_metrics]),
            }
            method_averages.append(avg)

        # === STEP 3: Normalisasi Min-Max pada rata-rata metrik ===
        #
        # Karena skala tiap metrik berbeda-beda, kita normalisasi ke rentang [0, 1]
        # menggunakan rumus Min-Max:
        #
        #   normalized = (nilai - min) / (max - min)
        #
        # Untuk metrik "higher is better" (Silhouette, Dunn, Calinski-Harabasz):
        #   → langsung gunakan hasil normalisasi
        #
        # Untuk metrik "lower is better" (Davies-Bouldin):
        #   → dibalik: normalized = 1 - ((nilai - min) / (max - min))
        #   → sehingga nilai DB rendah → skor normalisasi tinggi

        metric_keys = ['silhouette', 'dunn', 'davies_bouldin', 'calinski_harabasz']

        # Cari min & max tiap metrik dari 3 rata-rata metode
        mins = {}
        maxs = {}
        for key in metric_keys:
            values = [m[key] for m in method_averages]
            mins[key] = min(values)
            maxs[key] = max(values)

        # === STEP 4: Hitung skor akhir per metode ===
        #
        # Setiap metrik ternormalisasi diberi bobot sama (25%).
        # Skor Akhir = 0.25×Silhouette + 0.25×Dunn + 0.25×(1-DB) + 0.25×CH
        #
        # Bobot merata dipilih agar tidak ada bias terhadap satu metrik tertentu.
        # Skor akhir berkisar 0.0 (terburuk) sampai 1.0 (terbaik).

        for m in method_averages:
            norm = {}
            for key in metric_keys:
                range_val = maxs[key] - mins[key]
                if range_val == 0:
                    # Semua metode menghasilkan nilai identik → skor netral
                    norm[key] = 0.5
                else:
                    normalized = (m[key] - mins[key]) / range_val
                    if key == 'davies_bouldin':
                        # Inverskan: DB rendah = baik → skor tinggi
                        norm[key] = 1.0 - normalized
                    else:
                        norm[key] = normalized

            m['norm_silhouette'] = norm['silhouette']
            m['norm_dunn'] = norm['dunn']
            m['norm_davies_bouldin'] = norm['davies_bouldin']
            m['norm_calinski_harabasz'] = norm['calinski_harabasz']

            # Skor akhir = rata-rata berbobot merata
            m['final_score'] = (
                norm['silhouette'] * 0.25 +
                norm['dunn'] * 0.25 +
                norm['davies_bouldin'] * 0.25 +
                norm['calinski_harabasz'] * 0.25
            )

        # === STEP 5: Ranking — metode dengan skor tertinggi = rank 1 ===
        method_averages.sort(key=lambda x: -x['final_score'])
        for rank, m in enumerate(method_averages, start=1):
            m['rank'] = rank

        best_method = method_averages[0]['method']
        best_method_display = method_averages[0]['method_display']

        # Format angka untuk tampilan
        evaluation_data = []
        for m in method_averages:
            evaluation_data.append({
                'method': m['method'],
                'method_display': m['method_display'],
                'description': m['description'],
                'silhouette': round(m['silhouette'], 4),
                'dunn': round(m['dunn'], 4),
                'davies_bouldin': round(m['davies_bouldin'], 4),
                'calinski_harabasz': round(m['calinski_harabasz'], 2),
                'norm_silhouette': round(m['norm_silhouette'], 4),
                'norm_dunn': round(m['norm_dunn'], 4),
                'norm_davies_bouldin': round(m['norm_davies_bouldin'], 4),
                'norm_calinski_harabasz': round(m['norm_calinski_harabasz'], 4),
                'final_score': round(m['final_score'], 4),
                'rank': m['rank'],
                'score_pct': round(m['final_score'] * 100, 1),
            })

        # Format detail per-run (30 baris) untuk tabel detail
        detail_data = []
        for r in all_runs:
            detail_data.append({
                'method': r['method'],
                'method_display': r['method_display'],
                'run': r['run'],
                'silhouette': round(r['silhouette'], 4),
                'dunn': round(r['dunn'], 4),
                'davies_bouldin': round(r['davies_bouldin'], 4),
                'calinski_harabasz': round(r['calinski_harabasz'], 2),
            })

        context = {
            'evaluation_data': evaluation_data,
            'detail_data': detail_data,
            'best_method': best_method,
            'best_method_display': best_method_display,
            'n_clusters': n_clusters,
            'n_repeats': n_repeats,
            'n_students': n_students,
            'total_available': total_available,
        }

        return render(request, 'clustering/evaluation.html', context)

    except Exception as e:
        return render(request, 'clustering/error.html', {'error': str(e)})


def export_results(request, method_name):
    try:
        df = load_data()
        agg_df = aggregate_student_data(df)
        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
        
        X = normalized_df[feature_cols].values
        n_clusters = int(request.GET.get('n_clusters', 3))
        
        if method_name == 'kmeans':
            model = KMeans(n_clusters=n_clusters, init='random', n_init=10, random_state=42)
        elif method_name == 'kmeans_++':
            model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
        elif method_name == 'minibatchkmeans':
            model = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=100)
        else:
            raise ValueError(f"Unknown method: {method_name}")
        
        labels = model.fit_predict(X)
        agg_df['cluster'] = labels
        
        export_data = {
            'method': method_name,
            'n_clusters': n_clusters,
            'students': []
        }
        
        for _, row in agg_df.iterrows():
            export_data['students'].append({
                'id_siswa': int(row['id_siswa']),
                'nama_siswa': row['nama_siswa'],
                'cluster': int(row['cluster']),
                'nilai_rata_rata': float((row['nilai_linear'] + row['nilai_incremental'] + row['nilai_exponential']) / 3)
            })
        
        return JsonResponse(export_data)
    
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)