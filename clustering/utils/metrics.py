"""
utils/metrics.py
Implementasi Dunn Index untuk evaluasi clustering
"""
import numpy as np
from scipy.spatial.distance import cdist, pdist


def dunn_index(X, labels):
    """
    Menghitung Dunn Index untuk evaluasi clustering.
    
    Dunn Index = min_inter_cluster_distance / max_intra_cluster_distance
    
    Nilai lebih tinggi = clustering lebih baik
    (cluster terpisah dengan baik dan compact)
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, n_features)
        Data yang telah di-cluster
    labels : array-like, shape (n_samples,)
        Label cluster untuk setiap sampel
    
    Returns:
    --------
    dunn : float
        Dunn Index score
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters < 2:
        # Jika hanya 1 cluster, Dunn Index tidak terdefinisi
        return 0.0
    
    # 1. Hitung maksimum intra-cluster distance (diameter cluster)
    max_intra = 0.0
    for label in unique_labels:
        cluster_points = X[labels == label]
        if len(cluster_points) > 1:
            # Diameter = maksimum jarak antar titik dalam cluster
            intra_dists = pdist(cluster_points, metric='euclidean')
            if len(intra_dists) > 0:
                max_intra = max(max_intra, np.max(intra_dists))
    
    # Handle edge case: jika semua cluster hanya punya 1 titik
    if max_intra == 0:
        max_intra = 1e-10  # Hindari division by zero
    
    # 2. Hitung minimum inter-cluster distance
    min_inter = float('inf')
    for i, label_i in enumerate(unique_labels):
        for label_j in unique_labels[i+1:]:
            cluster_i = X[labels == label_i]
            cluster_j = X[labels == label_j]
            
            # Hitung jarak minimum antar cluster
            # (jarak terdekat antara dua titik dari cluster berbeda)
            inter_dists = cdist(cluster_i, cluster_j, metric='euclidean')
            min_dist = np.min(inter_dists)
            min_inter = min(min_inter, min_dist)
    
    # Handle edge case: jika ada overlap sempurna
    if min_inter == float('inf') or min_inter == 0:
        return 0.0
    
    # 3. Dunn Index = min_inter / max_intra
    dunn = min_inter / max_intra
    
    return dunn


def safe_normalize(values, higher_is_better=True):
    """
    Normalisasi array nilai ke rentang [0, 1] dengan penanganan edge case.
    
    Parameters:
    -----------
    values : list or array
        Nilai yang akan dinormalisasi
    higher_is_better : bool
        True jika nilai tinggi lebih baik, False jika rendah lebih baik
    
    Returns:
    --------
    normalized : list
        Nilai yang telah dinormalisasi [0, 1]
    """
    values = np.array(values)
    min_val = np.min(values)
    max_val = np.max(values)
    
    # Handle edge case: semua nilai sama
    if max_val - min_val < 1e-10:
        return [0.5] * len(values)  # Return nilai tengah
    
    # Normalisasi ke [0, 1]
    normalized = (values - min_val) / (max_val - min_val)
    
    # Jika lebih kecil lebih baik, inverse normalisasi
    if not higher_is_better:
        normalized = 1 - normalized
    
    return normalized.tolist()


def calculate_composite_score(silhouette, davies_bouldin, dunn, 
                              all_silhouettes, all_davies, all_dunns):
    """
    Menghitung composite score untuk menentukan metode clustering terbaik.
    
    Logika:
    1. Normalisasi setiap metrik ke [0, 1]
    2. Silhouette: (score + 1) / 2 (range [-1, 1] → [0, 1])
    3. Davies-Bouldin: normalisasi lalu inverse (lebih kecil lebih baik)
    4. Dunn: normalisasi (lebih besar lebih baik)
    5. Composite = rata-rata ketiga metrik ternormalisasi
    
    Parameters:
    -----------
    silhouette, davies_bouldin, dunn : float
        Metrik untuk metode tertentu
    all_silhouettes, all_davies, all_dunns : list
        Semua metrik dari semua metode (untuk normalisasi)
    
    Returns:
    --------
    composite : float
        Composite score [0, 1]
    """
    # Normalisasi Silhouette [-1, 1] → [0, 1]
    silhouette_norm = (silhouette + 1) / 2
    
    # Normalisasi Davies-Bouldin (lebih kecil lebih baik)
    db_normalized = safe_normalize(all_davies, higher_is_better=False)
    db_norm = db_normalized[all_davies.index(davies_bouldin)]
    
    # Normalisasi Dunn Index (lebih besar lebih baik)
    dunn_normalized = safe_normalize(all_dunns, higher_is_better=True)
    dunn_norm = dunn_normalized[all_dunns.index(dunn)]
    
    # Composite score = rata-rata
    composite = (silhouette_norm + db_norm + dunn_norm) / 3
    
    return composite