import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
import base64
import json

from django.shortcuts import render
from django.http import JsonResponse
from django.db import connections
from django.views.decorators.csrf import csrf_exempt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from .ai_descriptions import generate_cluster_descriptions_with_ai


DEFAULT_N_STUDENTS = 10 

def load_data():
    return load_mysql_data()


def load_mysql_data():
    sql_main = """
        SELECT
            r.kode_siswa        AS id_siswa,
            p.nama              AS nama_siswa,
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

    sql_transactions = """
        SELECT
            j.kode_siswa    AS id_siswa,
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
            cursor.execute(sql_main)
            main_columns = [col[0] for col in cursor.description]
            main_rows = cursor.fetchall()

            cursor.execute(sql_transactions)
            trans_rows = cursor.fetchall()

        df = pd.DataFrame(main_rows, columns=main_columns)

        if df.empty:
            raise RuntimeError("Tidak ada data di tabel data_rekap_tugas_siswa")

        # id_siswa, kode_tugas) → [{'kode_transaksi', 'evaluasi'}, ...]
        trans_lookup: dict = {}
        for id_siswa, kode_tugas, kode_transaksi, evaluasi in trans_rows:
            key = (id_siswa, kode_tugas)
            trans_lookup.setdefault(key, []).append({
                'kode_transaksi': kode_transaksi,
                'evaluasi': evaluasi,
            })

        # Gabungkan ke DataFrame
        df['transaction_cols'] = df.apply(
            lambda r: trans_lookup.get((r['id_siswa'], r['kode_tugas']), []),
            axis=1,
        )

        # Hitung skor per kode_transaksi — setiap kode jadi kolom (nilai 0-3)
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

        # Cleaning & validasi numerik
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
        raise RuntimeError(f"Gagal memuat data MySQL: {e}") from e


def aggregate_student_data(df):
    agg_dict = {
        'nilai_linear': 'mean',
        'nilai_incremental': 'mean',
        'nilai_exponential': 'mean',
        'waktu_pengerjaan': 'mean',
        'frekuensi_jawab': 'sum',
    }

    skip_cols = {
        'id_siswa', 'nama_siswa', 'kode_tugas', 'transaction_cols',
        'nilai_linear', 'nilai_incremental', 'nilai_exponential',
        'waktu_pengerjaan', 'frekuensi_jawab',
    }
    for col in df.columns:
        if col not in skip_cols and col not in agg_dict:
            agg_dict[col] = 'mean'

    return df.groupby(['id_siswa', 'nama_siswa'], as_index=False).agg(agg_dict)


def normalize_features(df, exclude_transactions=False):
    if exclude_transactions:
        feature_cols = [
            'nilai_linear', 'nilai_incremental', 'nilai_exponential',
            'waktu_pengerjaan', 'frekuensi_jawab',
        ]
    else:
        feature_cols = [c for c in df.columns if c not in ('id_siswa', 'nama_siswa')]

    scaler = StandardScaler()
    normalized_data = scaler.fit_transform(df[feature_cols])

    normalized_df = pd.DataFrame(normalized_data, columns=feature_cols, index=df.index)
    normalized_df['id_siswa'] = df['id_siswa'].values
    normalized_df['nama_siswa'] = df['nama_siswa'].values

    return normalized_df, scaler, feature_cols


# METRICS
def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    from scipy.spatial.distance import cdist

    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_clusters < 2:
        return 0.0

    clusters = [X[labels == lbl] for lbl in unique_labels]

    # Minimum inter-cluster distance
    min_inter = float('inf')
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            dists = cdist(clusters[i], clusters[j])
            min_inter = min(min_inter, dists.min())

    # Maximum intra-cluster distance (diameter)
    max_intra = 0.0
    for cluster in clusters:
        if len(cluster) > 1:
            dists = cdist(cluster, cluster)
            max_intra = max(max_intra, dists.max())

    if max_intra == 0:
        return 0.0

    return float(min_inter / max_intra)


def calculate_metrics(X: np.ndarray, labels: np.ndarray, model=None) -> dict:
    n_unique = len(np.unique(labels))
    if n_unique > 1 and len(X) > n_unique:
        sil_sample = min(len(X), 500)
        return {
            'silhouette': silhouette_score(X, labels, sample_size=sil_sample, random_state=42),
            'davies_bouldin': davies_bouldin_score(X, labels),
            'calinski_harabasz': calinski_harabasz_score(X, labels),
            'dunn': dunn_index(X, labels),
        }
    return {
        'silhouette': 0.0,
        'davies_bouldin': 999.0,
        'calinski_harabasz': 0.0,
        'dunn': 0.0,
    }


def calculate_composite_score(metrics: dict) -> float:
    db_score = 1 / (1 + metrics['davies_bouldin']) if metrics['davies_bouldin'] > 0 else 0
    ch_score = metrics['calinski_harabasz'] / 1000.0
    return (
        metrics['silhouette'] * 0.25
        + db_score * 0.25
        + metrics['dunn'] * 0.25
        + ch_score * 0.25
    )


def calculate_cluster_statistics(df: pd.DataFrame, labels: np.ndarray, feature_cols: list) -> dict:
    df_copy = df.copy()
    df_copy['cluster'] = labels

    cluster_stats = {}
    for cluster_id in sorted(df_copy['cluster'].unique()):
        cluster_data = df_copy[df_copy['cluster'] == cluster_id]
        stats: dict = {
            'count': len(cluster_data),
            'percentage': len(cluster_data) / len(df_copy) * 100,
        }
        for col in feature_cols:
            if col in cluster_data.columns:
                stats[col] = cluster_data[col].mean()

        # Kolom transaksi dinamis (kode TR001, TR002, dst) dari MySQL
        trx_cols = [
            c for c in df.columns
            if c not in ('id_siswa', 'nama_siswa', 'kode_tugas',
                         'transaction_cols', 'cluster')
            and c not in feature_cols
        ]
        for col in trx_cols:
            stats[col] = df_copy.loc[cluster_data.index, col].mean()

        cluster_stats[cluster_id] = stats

    return cluster_stats


def fig_to_base64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    plt.close(fig)
    return img_base64


def create_scatter_plot(X: np.ndarray, labels: np.ndarray, title: str = "Cluster Visualization") -> str:
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    unique_labels = sorted(set(labels))
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels)))

    for cluster_id, color in zip(unique_labels, colors):
        mask = labels == cluster_id
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=[color], label=f'Cluster {cluster_id}',
            s=80, alpha=0.7, edgecolors='black', linewidth=0.5,
        )

    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=11)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=9)
    plt.tight_layout()
    return fig_to_base64(fig)


def index(request):
    try:
        df = load_data()
        agg_df = aggregate_student_data(df)

        total_available = len(agg_df)
        n_students_param = request.GET.get('n_students', '')
        if n_students_param and n_students_param.isdigit():
            n_students = max(3, min(int(n_students_param), total_available))
        else:
            n_students = min(DEFAULT_N_STUDENTS, total_available) if DEFAULT_N_STUDENTS else total_available
        agg_df = agg_df.sample(n=n_students, random_state=42).reset_index(drop=True)

        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
        X = normalized_df[feature_cols].values
        n_clusters = int(request.GET.get('n_clusters', 3))

        models_cfg = {
            'kmeans': KMeans(n_clusters=n_clusters, init='random', n_init=20,
                             max_iter=500, random_state=42),
            'kmeans_++': KMeans(n_clusters=n_clusters, init='k-means++', n_init=10,
                                max_iter=300, random_state=42),
            'minibatchkmeans': MiniBatchKMeans(n_clusters=n_clusters, init='k-means++',
                                               batch_size=10, max_iter=100,
                                               n_init=3, random_state=42),
        }

        results = {}
        for method_key, model in models_cfg.items():
            labels = model.fit_predict(X)
            metrics = calculate_metrics(X, labels, model)
            results[method_key] = {
                'labels': labels,
                'metrics': metrics,
                'composite_score': calculate_composite_score(metrics),
                'visualization': create_scatter_plot(X, labels, method_key),
            }

        best_method = max(results, key=lambda k: results[k]['composite_score'])

        comparison_data = [
            {
                'method': key,
                'method_display': key.replace('_', ' ').upper(),
                'silhouette': round(r['metrics']['silhouette'], 4),
                'davies_bouldin': round(r['metrics']['davies_bouldin'], 4),
                'dunn': round(r['metrics']['dunn'], 4),
                'calinski_harabasz': round(r['metrics']['calinski_harabasz'], 2),
                'composite_score': round(r['composite_score'], 4),
                'visualization': r['visualization'],
            }
            for key, r in results.items()
        ]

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

        total_available = len(agg_df)
        n_students_param = request.GET.get('n_students', '')
        if n_students_param and n_students_param.isdigit():
            n_students = max(3, min(int(n_students_param), total_available))
        else:
            n_students = min(DEFAULT_N_STUDENTS, total_available) if DEFAULT_N_STUDENTS else total_available
        agg_df = agg_df.sample(n=n_students, random_state=42).reset_index(drop=True)

        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
        X = normalized_df[feature_cols].values
        n_clusters = int(request.GET.get('n_clusters', 3))

        if method_name == 'kmeans':
            model = KMeans(n_clusters=n_clusters, init='random', n_init=10, random_state=42)
        elif method_name == 'kmeans_++':
            model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
        elif method_name == 'minibatchkmeans':
            model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=100, random_state=42)
        else:
            raise ValueError(f"Unknown method: {method_name}")

        labels = model.fit_predict(X)
        metrics = calculate_metrics(X, labels, model)
        agg_df['cluster'] = labels

        cluster_stats = calculate_cluster_statistics(agg_df, labels, feature_cols)
        cluster_descriptions = generate_cluster_descriptions_with_ai(cluster_stats, agg_df)

        # create_scatter_plot dipanggil sekali (duplikasi dihapus)
        viz_scatter = create_scatter_plot(X, labels, f"Method: {method_name}")

        student_columns = [
            'id_siswa', 'nama_siswa',
            'nilai_linear', 'nilai_incremental', 'nilai_exponential',
            'waktu_pengerjaan', 'frekuensi_jawab',
        ]

        cluster_details = [
            {
                'cluster_id': int(cluster_id),
                'count': int((agg_df['cluster'] == cluster_id).sum()),
                'description': cluster_descriptions.get(cluster_id, 'No description available'),
                'students': agg_df[agg_df['cluster'] == cluster_id][student_columns]
                            .to_dict('records')[:10],
            }
            for cluster_id in sorted(np.unique(labels))
        ]

        context = {
            'method_name': method_name,
            'method_display': method_name.replace('_', ' ').upper(),
            'metrics': metrics,
            'composite_score': calculate_composite_score(metrics),
            'n_clusters': n_clusters,
            'n_students': n_students,
            'total_available': total_available,
            'total_data': len(agg_df),
            'visualization': viz_scatter,
            'cluster_details': cluster_details,
            'cluster_descriptions': cluster_descriptions,
        }
        return render(request, 'clustering/detail.html', context)

    except Exception as e:
        return render(request, 'clustering/error.html', {'error': str(e)})

# untuk evaluasi metrik dengan loop
def evaluation(request):
    try:
        df = load_data()
        agg_df = aggregate_student_data(df)

        total_available = len(agg_df)
        n_students_param = request.GET.get('n_students', '')
        if n_students_param and n_students_param.isdigit():
            n_students = max(3, min(int(n_students_param), total_available))
        else:
            n_students = min(DEFAULT_N_STUDENTS, total_available) if DEFAULT_N_STUDENTS else total_available
        agg_df = agg_df.sample(n=n_students, random_state=42).reset_index(drop=True)

        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
        X = normalized_df[feature_cols].values

        n_clusters = 3
        n_repeats = 10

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

        all_runs = []
        method_averages = []

        for method_key, method_info in methods.items():
            run_metrics = []

            for i in range(n_repeats):
                seed = 42 + i
                if method_key == 'kmeans':
                    model = KMeans(n_clusters=n_clusters, init='random',
                                   n_init=10, max_iter=300, random_state=seed)
                elif method_key == 'kmeans_++':
                    model = KMeans(n_clusters=n_clusters, init='k-means++',
                                   n_init=10, max_iter=300, random_state=seed)
                else:
                    model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=64,
                                           max_iter=100, n_init=3, random_state=seed)

                labels = model.fit_predict(X)
                metrics = calculate_metrics(X, labels, model)

                all_runs.append({
                    'method': method_key,
                    'method_display': method_info['display'],
                    'run': i + 1,
                    **{k: metrics[k] for k in ('silhouette', 'dunn', 'davies_bouldin', 'calinski_harabasz')},
                })
                run_metrics.append(metrics)

            method_averages.append({
                'method': method_key,
                'method_display': method_info['display'],
                'description': method_info['description'],
                'silhouette': np.mean([m['silhouette'] for m in run_metrics]),
                'dunn': np.mean([m['dunn'] for m in run_metrics]),
                'davies_bouldin': np.mean([m['davies_bouldin'] for m in run_metrics]),
                'calinski_harabasz': np.mean([m['calinski_harabasz'] for m in run_metrics]),
            })

        # Normalisasi Min-Max
        metric_keys = ['silhouette', 'dunn', 'davies_bouldin', 'calinski_harabasz']
        mins = {k: min(m[k] for m in method_averages) for k in metric_keys}
        maxs = {k: max(m[k] for m in method_averages) for k in metric_keys}

        for m in method_averages:
            norm = {}
            for key in metric_keys:
                rng = maxs[key] - mins[key]
                normalized = (m[key] - mins[key]) / rng if rng != 0 else 0.5
                norm[key] = (1.0 - normalized) if key == 'davies_bouldin' else normalized
            m.update({f'norm_{k}': norm[k] for k in metric_keys})
            m['final_score'] = sum(norm[k] * 0.25 for k in metric_keys)

        method_averages.sort(key=lambda x: -x['final_score'])
        for rank, m in enumerate(method_averages, start=1):
            m['rank'] = rank

        best_method = method_averages[0]['method']
        best_method_display = method_averages[0]['method_display']

        evaluation_data = [
            {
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
                'score_pct': round(m['final_score'] * 100, 1),
                'rank': m['rank'],
            }
            for m in method_averages
        ]

        detail_data = [
            {
                'method': r['method'],
                'method_display': r['method_display'],
                'run': r['run'],
                'silhouette': round(r['silhouette'], 4),
                'dunn': round(r['dunn'], 4),
                'davies_bouldin': round(r['davies_bouldin'], 4),
                'calinski_harabasz': round(r['calinski_harabasz'], 2),
            }
            for r in all_runs
        ]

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

#for API thing
# @csrf_exempt
# def api_cluster_detail(request):
#     if request.method != 'POST':
#         return JsonResponse({'error': 'POST only'}, status=405)

#     try:
#         body = json.loads(request.body)
#         method_name = body.get('method', 'kmeans_++')
#         n_clusters = int(body.get('n_clusters', 3))

#         df = load_data()
#         agg_df = aggregate_student_data(df)
#         normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
#         X = normalized_df[feature_cols].values

#         if method_name == 'kmeans':
#             model = KMeans(n_clusters=n_clusters, init='random', n_init=10)
#         elif method_name == 'kmeans_++':
#             model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10)
#         elif method_name == 'minibatchkmeans':
#             model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=64)
#         else:
#             return JsonResponse({'error': 'Unknown method'}, status=400)

#         labels = model.fit_predict(X)
#         agg_df['cluster'] = labels

#         cluster_stats = calculate_cluster_statistics(agg_df, labels, feature_cols)
#         cluster_descriptions = generate_cluster_descriptions_with_ai(cluster_stats, agg_df)

#         clusters = [
#             {
#                 'cluster_id': int(cluster_id),
#                 'description': cluster_descriptions.get(cluster_id, 'No description'),
#                 'count': int((agg_df['cluster'] == cluster_id).sum()),
#                 'students': [
#                     {
#                         'id_siswa': row['id_siswa'],
#                         'nama_siswa': row['nama_siswa'],
#                         'nilai_rata_rata': round(
#                             (row['nilai_linear'] + row['nilai_incremental'] + row['nilai_exponential']) / 3, 2
#                         ),
#                         'waktu_pengerjaan': int(row['waktu_pengerjaan']),
#                         'frekuensi_jawab': int(row['frekuensi_jawab']),
#                     }
#                     for _, row in agg_df[agg_df['cluster'] == cluster_id].iterrows()
#                 ],
#             }
#             for cluster_id in sorted(agg_df['cluster'].unique())
#         ]

#         return JsonResponse({'method': method_name, 'n_clusters': n_clusters, 'clusters': clusters})

#     except Exception as e:
#         return JsonResponse({'error': str(e)}, status=500)

@csrf_exempt
def api_cluster_detail(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)

    try:
        body = json.loads(request.body)
        method_name = body.get('method', 'kmeans_++')
        n_clusters = int(body.get('n_clusters', 3))
        n_students_param = body.get('n_students', None)

        # 1. Load & aggregate data dari database
        df = load_data()
        agg_df = aggregate_student_data(df)

        total_available = len(agg_df)
        if n_students_param and str(n_students_param).isdigit():
            n_students = max(3, min(int(n_students_param), total_available))
        else:
            n_students = min(DEFAULT_N_STUDENTS, total_available) if DEFAULT_N_STUDENTS else total_available
        agg_df = agg_df.sample(n=n_students, random_state=42).reset_index(drop=True)

        # 2. Normalisasi fitur
        normalized_df, scaler, feature_cols = normalize_features(agg_df, exclude_transactions=True)
        X = normalized_df[feature_cols].values

        # 3. Pilih model clustering
        if method_name == 'kmeans':
            model = KMeans(n_clusters=n_clusters, init='random', n_init=10, random_state=42)
        elif method_name == 'kmeans_++':
            model = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
        elif method_name == 'minibatchkmeans':
            model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=64, n_init=3, random_state=42)
        else:
            return JsonResponse({'error': f'Unknown method: {method_name}'}, status=400)

        # 4. Fit & Predict
        labels = model.fit_predict(X)
        agg_df['cluster'] = labels

        # 5. Hitung statistik & deskripsi AI
        cluster_stats = calculate_cluster_statistics(agg_df, labels, feature_cols)
        cluster_descriptions = generate_cluster_descriptions_with_ai(cluster_stats, agg_df)

        # 6. Susun response JSON
        clusters = [
            {
                'cluster_id': int(cluster_id),
                'description': cluster_descriptions.get(int(cluster_id), 'No description'),
                'count': int((agg_df['cluster'] == cluster_id).sum()),
                'students': [
                    {
                        'id_siswa': row['id_siswa'],
                        'nama_siswa': row['nama_siswa'],
                        'nilai_rata_rata': round(
                            (row['nilai_linear'] + row['nilai_incremental'] + row['nilai_exponential']) / 3, 2
                        ),
                        'waktu_pengerjaan': int(row['waktu_pengerjaan']),
                        'frekuensi_jawab': int(row['frekuensi_jawab']),
                    }
                    for _, row in agg_df[agg_df['cluster'] == cluster_id].iterrows()
                ],
            }
            for cluster_id in sorted(agg_df['cluster'].unique())
        ]

        return JsonResponse({
            'status': 'success',
            'method': method_name,
            'n_clusters': n_clusters,
            'n_students': n_students,
            'total_available': total_available,
            'clusters': clusters,
        })

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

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
            model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=100, random_state=42)
        else:
            raise ValueError(f"Unknown method: {method_name}")

        labels = model.fit_predict(X)
        agg_df['cluster'] = labels

        export_data = {
            'method': method_name,
            'n_clusters': n_clusters,
            'students': [
                {
                    'id_siswa': int(row['id_siswa']),
                    'nama_siswa': row['nama_siswa'],
                    'cluster': int(row['cluster']),
                    'nilai_rata_rata': round(
                        (row['nilai_linear'] + row['nilai_incremental'] + row['nilai_exponential']) / 3, 4
                    ),
                }
                for _, row in agg_df.iterrows()
            ],
        }
        return JsonResponse(export_data)

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)