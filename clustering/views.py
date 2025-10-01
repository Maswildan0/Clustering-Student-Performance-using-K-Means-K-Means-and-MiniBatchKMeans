# views.py
from django.shortcuts import render
from django.http import JsonResponse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import io, base64
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from django.shortcuts import render
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score, normalized_mutual_info_score
)
# --- DB helper ---
# def get_data():
#     conn = mysql.connector.connect(
#         host="localhost",
#         user="root",
#         password="",
#         database="jurnal_esaku"
#     )
#     query = """
#         SELECT id_siswa, nama, rata_linear, rata_increment, rata_exponential, jml_jawab
#         FROM rekap_nilai_siswa
#     """
#     df = pd.read_sql(query, conn)
#     conn.close()
#     return df



def index(request):
    return render(request, "index.html")  # looks inside templates/


def get_synthetic_data():
    return pd.read_csv("synthetic_dataset.csv")

def fig_to_base64():
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

# --- Views ---
def landing_page(request):
    return render(request, "landing.html")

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
            "davies_bouldin": float(davies_bouldin_score(X, labels))
        }
    # optional: bisa ditambah ARI & NMI kalau ada ground truth di df
    return results

def synthetic_optimal_k_analysis(request):
    import matplotlib.pyplot as plt
    df = get_synthetic_data()
    X = df[["rata_linear", "rata_increment", "rata_exponential", "jml_jawab"]].fillna(0)
    
    max_k = int(request.GET.get("max_k", 8))
    k_range = range(2, max_k + 1)
    inertias, silhouette_scores = [], []

    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, labels))

    # Buat grafik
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
    mbk = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10, batch_size=256, random_state=42)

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
        'best_method': max(evaluation_results.keys(), key=lambda x: evaluation_results[x]['silhouette'])
    }

    return render(request, "evaluation.html", {
        "evaluation_results": evaluation_results,
        "summary_stats": summary_stats,
        "k": k
    })

# --- View: visualisasi compare ---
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
    mbk = MiniBatchKMeans(n_clusters=k, init="k-means++", n_init=10, batch_size=256, random_state=42)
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