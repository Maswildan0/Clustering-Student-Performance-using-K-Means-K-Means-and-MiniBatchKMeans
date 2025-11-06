




from django.shortcuts import render, redirect
from django.http import JsonResponse, Http404
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io, base64
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score
)
import mysql.connector

# Import custom metrics
from .utils.metrics import dunn_index, calculate_composite_score


def index(request):
    return render(request, "index.html")


# def get_synthetic_data():
#     """Load dataset - bisa dari CSV atau generate dummy data"""
#     try:
#         return pd.read_csv("synthetic_dataset.csv")
#     except FileNotFoundError:
#         # Generate dummy data jika CSV tidak ada
#         np.random.seed(42)
#         n_samples = 300
#         data = {
#             'id_siswa': range(1, n_samples + 1),
#             'nama': [f'Student_{i}' for i in range(1, n_samples + 1)],
#             'rata_linear': np.random.uniform(50, 100, n_samples),
#             'rata_increment': np.random.uniform(40, 95, n_samples),
#             'rata_exponential': np.random.uniform(45, 90, n_samples),
#             'jml_jawab': np.random.randint(20, 100, n_samples)
#         }
#         return pd.DataFrame(data)

def get_synthetic_data():
    """Ambil dataset dari database MySQL"""
    try:
        # Koneksi ke database
        conn = mysql.connector.connect(
            host="localhost",
            user="root",
            password="",  # ubah sesuai password MySQL-mu
            database="jurnal_esaku"  # ubah sesuai nama database kamu
        )

        query = """
        SELECT id_siswa, nama, rata_linear, rata_increment, rata_exponential, jml_jawab
        FROM rekap_nilai_siswa
        WHERE rata_linear IS NOT NULL
        """
        
        # Baca hasil query ke DataFrame
        df = pd.read_sql(query, conn)
        return df

    except mysql.connector.Error as err:
        print(f"❌ Error koneksi database: {err}")
        # Kembalikan dataframe kosong biar sistem gak crash
        return pd.DataFrame(columns=[
            "id_siswa", "nama", "rata_linear", "rata_increment", "rata_exponential", "jml_jawab"
        ])

    finally:
        if 'conn' in locals() and conn.is_connected():
            conn.close()



def fig_to_base64():
    """Convert matplotlib figure to base64 string"""
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def landing_page(request):
    return render(request, "landing.html")


# ==================== UPDATED: Dashboard dengan Best Method ====================
def dashboard(request):
    """
    Dashboard utama menampilkan 3 metode clustering dengan highlight 'Best Method'
    berdasarkan composite score dari Silhouette, Davies-Bouldin, dan Dunn Index
    """
    k = int(request.GET.get("k", 3))
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)

    # PCA untuk visualisasi 2D
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    # Dictionary untuk menyimpan hasil
    results = {}
    methods_info = []
    
    # === 1. KMeans (Random Initialization) ===
    # km_rand = KMeans(n_clusters=k, init="random", n_init=10, random_state=42)
    km_rand = KMeans(
        n_clusters=k,
        init="random",
        n_init=20,
        max_iter=500,
        algorithm="lloyd",
        random_state=None  # biarkan acak
    )

    labels_rand = km_rand.fit_predict(X)
    
    # Hitung semua metrik
    sil_rand = silhouette_score(X, labels_rand)
    db_rand = davies_bouldin_score(X, labels_rand)
    dunn_rand = dunn_index(X, labels_rand)
    
    # Plot
    plt.figure(figsize=(6, 5))
    for c in sorted(set(labels_rand)):
        pts = X2[labels_rand == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=30, label=f"Cluster {c}", alpha=0.7)
    plt.legend()
    plt.title("KMeans (Random Initialization)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True, alpha=0.3)
    
    results['kmeans'] = {
        'image': fig_to_base64(),
        'name': 'KMeans',
        'description': 'Standard KMeans with random initialization',
        'silhouette': round(sil_rand, 4),
        'davies_bouldin': round(db_rand, 4),
        'dunn': round(dunn_rand, 4),
        'n_clusters': k
    }
    
    methods_info.append({
        'key': 'kmeans',
        'silhouette': sil_rand,
        'davies_bouldin': db_rand,
        'dunn': dunn_rand
    })

    # === 2. KMeans++ ===
    # km_pp = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km_pp = KMeans(
        n_clusters=k,
        init="k-means++",
        n_init=10,
        max_iter=300,
        algorithm="lloyd",
        random_state=42
    )

    labels_pp = km_pp.fit_predict(X)
    
    sil_pp = silhouette_score(X, labels_pp)
    db_pp = davies_bouldin_score(X, labels_pp)
    dunn_pp = dunn_index(X, labels_pp)
    
    plt.figure(figsize=(6, 5))
    for c in sorted(set(labels_pp)):
        pts = X2[labels_pp == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=30, label=f"Cluster {c}", alpha=0.7)
    plt.legend()
    plt.title("KMeans++")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True, alpha=0.3)
    
    results['kmeans_plus'] = {
        'image': fig_to_base64(),
        'name': 'KMeans++',
        'description': 'KMeans with smart initialization (k-means++)',
        'silhouette': round(sil_pp, 4),
        'davies_bouldin': round(db_pp, 4),
        'dunn': round(dunn_pp, 4),
        'n_clusters': k
    }
    
    methods_info.append({
        'key': 'kmeans_plus',
        'silhouette': sil_pp,
        'davies_bouldin': db_pp,
        'dunn': dunn_pp
    })

    # === 3. MiniBatchKMeans ===
    # mbk = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10, 
    #                       batch_size=256, random_state=42)
    mbk = MiniBatchKMeans(
        n_clusters=k,
        init="k-means++",
        batch_size=64,  # kecilin supaya batch effect terasa
        max_iter=100,
        max_no_improvement=10,
        n_init=3,
        random_state=42
    )

    labels_mbk = mbk.fit_predict(X)
    
    sil_mbk = silhouette_score(X, labels_mbk)
    db_mbk = davies_bouldin_score(X, labels_mbk)
    dunn_mbk = dunn_index(X, labels_mbk)
    
    plt.figure(figsize=(6, 5))
    for c in sorted(set(labels_mbk)):
        pts = X2[labels_mbk == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=30, label=f"Cluster {c}", alpha=0.7)
    plt.legend()
    plt.title("MiniBatchKMeans")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(True, alpha=0.3)
    
    results['minibatch'] = {
        'image': fig_to_base64(),
        'name': 'MiniBatchKMeans',
        'description': 'Scalable variant using mini-batches',
        'silhouette': round(sil_mbk, 4),
        'davies_bouldin': round(db_mbk, 4),
        'dunn': round(dunn_mbk, 4),
        'n_clusters': k
    }
    
    methods_info.append({
        'key': 'minibatch',
        'silhouette': sil_mbk,
        'davies_bouldin': db_mbk,
        'dunn': dunn_mbk
    })

    # === Hitung Composite Score untuk menentukan Best Method ===
    all_silhouettes = [m['silhouette'] for m in methods_info]
    all_davies = [m['davies_bouldin'] for m in methods_info]
    all_dunns = [m['dunn'] for m in methods_info]
    
    best_method = None
    best_score = -1
    
    for method in methods_info:
        composite = calculate_composite_score(
            method['silhouette'],
            method['davies_bouldin'],
            method['dunn'],
            all_silhouettes,
            all_davies,
            all_dunns
        )
        method['composite_score'] = round(composite, 4)
        results[method['key']]['composite_score'] = round(composite, 4)
        
        if composite > best_score:
            best_score = composite
            best_method = method['key']
    
    # Tandai metode terbaik
    if best_method:
        results[best_method]['is_best'] = True

    return render(request, "dashboard.html", {
        "results": results,
        "k": k,
        "total_data": len(df),
        "best_method": best_method
    })


# ==================== UPDATED: Detail Method dengan semua metrik ====================
def detail_method(request, method):
    """
    Halaman detail untuk satu metode clustering
    Menampilkan scatter plot + semua metrik evaluasi + tabel data
    """
    k = int(request.GET.get("k", 3))
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)

    # PCA untuk visualisasi
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    # Pilih metode clustering
    method = method.lower()
    
    if method == "kmeans":
        model = KMeans(n_clusters=k, init="random", n_init=10, random_state=42)
        method_name = "KMeans (Random Init)"
    elif method == "kmeans_plus":
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        method_name = "KMeans++"
    elif method == "minibatch":
        model = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10, 
                               batch_size=256, random_state=42)
        method_name = "MiniBatchKMeans"
    else:
        raise Http404("Method not found")

    # Fit model
    labels = model.fit_predict(X)
    
    # Buat scatter plot
    plt.figure(figsize=(8, 6))
    for c in sorted(set(labels)):
        pts = X2[labels == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=40, label=f"Cluster {c}", alpha=0.7)
    plt.legend()
    plt.title(f"{method_name} - Clustering Results (k={k})")
    plt.xlabel("PC1 (First Principal Component)")
    plt.ylabel("PC2 (Second Principal Component)")
    plt.grid(True, alpha=0.3)
    img_base64 = fig_to_base64()

    # Tambahkan cluster label ke dataframe
    df["cluster"] = labels
    
    # === Hitung SEMUA metrik evaluasi ===
    metrics = {
        'silhouette': round(silhouette_score(X, labels), 4),
        'calinski': round(calinski_harabasz_score(X, labels), 2),
        'davies_bouldin': round(davies_bouldin_score(X, labels), 4),
        'dunn': round(dunn_index(X, labels), 4),
        'inertia': round(model.inertia_, 2) if hasattr(model, 'inertia_') else None
    }

    # Statistik per cluster
    cluster_stats = []
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_df = df[df["cluster"] == cluster_id]
        cluster_stats.append({
            'cluster_id': cluster_id,
            'count': len(cluster_df),
            'avg_linear': round(cluster_df['rata_linear'].mean(), 2),
            'avg_increment': round(cluster_df['rata_increment'].mean(), 2),
            'avg_exponential': round(cluster_df['rata_exponential'].mean(), 2),
            'avg_jawab': round(cluster_df['jml_jawab'].mean(), 2),
        })

    # Data tabel (first 100 rows)
    table_data = df.head(100).to_dict(orient='records')

    return render(request, "detail_method.html", {
        "method_name": method_name,
        "method": method,
        "img_base64": img_base64,
        "metrics": metrics,
        "cluster_stats": cluster_stats,
        "table_data": table_data,
        "k": k,
        "total_data": len(df)
    })


# ==================== Existing Views (Unchanged) ====================
def show_clusters(request):
    k = int(request.GET.get("k", 3))
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    plt.figure(figsize=(6, 5))
    for c in sorted(set(labels)):
        pts = X2[labels == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=30, label=f"Cluster {c}")
    plt.legend()
    plt.title("Clustering Result")
    img_base64 = fig_to_base64()

    df["cluster"] = labels
    cluster_data = {}
    for cluster_id in sorted(df["cluster"].unique()):
        cluster_data[cluster_id] = df[df["cluster"] == cluster_id].to_dict(orient="records")

    return render(request, "cluster.html", {
        "img_base64": img_base64,
        "cluster_data": cluster_data
    })


def evaluate_clustering(X, labels_dict, df):
    results = {}
    for method, labels in labels_dict.items():
        results[method] = {
            "silhouette": float(silhouette_score(X, labels)),
            "calinski": float(calinski_harabasz_score(X, labels)),
            "davies_bouldin": float(davies_bouldin_score(X, labels)),
            "dunn": float(dunn_index(X, labels))
        }
    return results


def synthetic_optimal_k_analysis(request):
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)
    
    max_k = int(request.GET.get("max_k", 8))
    k_range = range(2, max_k + 1)
    inertias, silhouette_scores = [], []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, labels))

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(k_range, inertias, 'bo-')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(k_range, silhouette_scores, 'ro-')
    plt.title('Silhouette Score')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.grid(True)

    plt.tight_layout()
    img_optimal_k = fig_to_base64()

    k_analysis_data = []
    for i, k in enumerate(k_range):
        k_analysis_data.append({
            "k": k,
            "inertia": round(inertias[i], 2),
            "silhouette": round(silhouette_scores[i], 4),
        })

    return render(request, "optimal_k.html", {
        "img_optimal_k": img_optimal_k,
        "k_analysis_data": k_analysis_data,
        "recommended_k": k_range[silhouette_scores.index(max(silhouette_scores))]
    })


def synthetic_evaluation(request):
    k = int(request.GET.get("k", 3))
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)

    km_rand = KMeans(n_clusters=k, init="random", n_init=10, random_state=42)
    km_pp = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    mbk = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10, 
                         batch_size=256, random_state=42)

    labels_dict = {
        'KMeans_Random': km_rand.fit_predict(X),
        'KMeans_Plus': km_pp.fit_predict(X),
        'MiniBatchKMeans': mbk.fit_predict(X)
    }

    evaluation_results = evaluate_clustering(X, labels_dict, df)

    summary_stats = {
        'total_students': len(df),
        'total_features': X.shape[1],
        'k_clusters': k,
        'best_method': max(evaluation_results.keys(), 
                          key=lambda x: evaluation_results[x]['silhouette'])
    }

    return render(request, "evaluation.html", {
        "evaluation_results": evaluation_results,
        "summary_stats": summary_stats,
        "k": k
    })


def synthetic_compare(request):
    k = int(request.GET.get("k", 3))
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)

    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)

    # KMeans Random
    km_rand = KMeans(n_clusters=k, init="random", n_init=10, random_state=42)
    labels_rand = km_rand.fit_predict(X)
    plt.figure(figsize=(4.6, 4.2))
    for c in sorted(set(labels_rand)):
        pts = X2[labels_rand == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=28, label=f"Cluster {c}")
    plt.title("KMeans (init=random)")
    img_kmeans_random = fig_to_base64()

    # KMeans++
    km_pp = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    labels_pp = km_pp.fit_predict(X)
    plt.figure(figsize=(4.6, 4.2))
    for c in sorted(set(labels_pp)):
        pts = X2[labels_pp == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=28, label=f"Cluster {c}")
    plt.title("KMeans++")
    img_kmeans_pp = fig_to_base64()

    # MiniBatch
    mbk = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10, 
                         batch_size=256, random_state=42)
    labels_mbk = mbk.fit_predict(X)
    plt.figure(figsize=(4.6, 4.2))
    for c in sorted(set(labels_mbk)):
        pts = X2[labels_mbk == c]
        plt.scatter(pts[:, 0], pts[:, 1], s=28, label=f"Cluster {c}")
    plt.title("MiniBatchKMeans")
    img_minibatch = fig_to_base64()

    return render(request, "compare.html", {
        "img_kmeans_random": img_kmeans_random,
        "img_kmeans_pp": img_kmeans_pp,
        "img_minibatch": img_minibatch,
        "k": k
    })