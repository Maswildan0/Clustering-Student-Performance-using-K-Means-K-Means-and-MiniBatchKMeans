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

def load_csv_data(csv_path='data_asli2.csv'):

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


def aggregate_student_data(df):
    agg_dict = {
        'nilai_linear': 'mean',
        'nilai_incremental': 'mean',
        'nilai_exponential': 'mean',
        'waktu_pengerjaan': 'mean',
        'frekuensi_jawab': 'sum',
        'pembayaran_biaya_di_muka': 'mean',
        'penerimaan_piutang_usaha': 'mean',
        'pembelian_perlengkapan': 'mean',
        'pembayaran_utang_usaha': 'mean',
        'pendapatan_diterima_di_muka': 'mean',
        'pembayaran_beban_operasional': 'mean',
        'utang_beban': 'mean',
    }
    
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
        df = load_csv_data()
        
        agg_df = aggregate_student_data(df)
        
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
            'total_students': len(agg_df)
        }
        
        return render(request, 'clustering/index.html', context)
    
    except Exception as e:
        return render(request, 'clustering/error.html', {'error': str(e)})


def detail_method(request, method_name):
    try:
        df = load_csv_data()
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


def export_results(request, method_name):
    try:
        df = load_csv_data()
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