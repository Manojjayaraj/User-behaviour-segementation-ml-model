import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Load the preprocessed dataset (scaled + encoded)
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_with_scaled.csv")
X = df.drop(columns=["user_id"], errors="ignore")  # exclude ID if present
pca = PCA(n_components=15)
X_pca = pca.fit_transform(X)
k = 5 
neigh = NearestNeighbors(n_neighbors=k)
nbrs = neigh.fit(X)
distances, indices = nbrs.kneighbors(X)

distances = np.sort(distances[:, k-1])
plt.figure(figsize=(8,5))
plt.plot(distances)
plt.title(f"{k}-distance graph (for eps tuning)")
plt.xlabel("Points sorted by distance")
plt.ylabel(f"Distance to {k}th nearest neighbor")
plt.show()



dbscan = DBSCAN(eps=3.0, min_samples=5)
df["cluster"] = dbscan.fit_predict(X)

print("✅ Cluster labels assigned (note: -1 = noise points)")

# -----------------------------
# 8. Cluster-Level User Identification & Profiling
# -----------------------------
if "user_id" in df.columns:
    cluster_profiles = df.groupby("cluster")["user_id"].apply(list)
else:
    cluster_profiles = df.groupby("cluster").size()

print("/nCluster Profiles:")
print(df["cluster"].value_counts())
print(cluster_profiles)

# Optional: summary statistics per cluster
cluster_summary = df.groupby("cluster").mean()
print("/nCluster Summary (average feature values per cluster):")
print(cluster_summary)

# -----------------------------
# 9. Cluster Evaluation Metrics
# -----------------------------
labels = df["cluster"].values

# Only compute metrics if there are at least 2 clusters (excluding noise)
if len(set(labels)) > 1 and -1 in set(labels) and len(set(labels)) > 2:
    silhouette = silhouette_score(X, labels)
    dbi = davies_bouldin_score(X, labels)
    chi = calinski_harabasz_score(X, labels)

    print("/nCluster Evaluation Metrics:")
    print(f"Silhouette Score: {silhouette:.3f}")
    print(f"Davies–Bouldin Index: {dbi:.3f}")
    print(f"Calinski–Harabasz Index: {chi:.3f}")
else:
    print("/n⚠️ Not enough valid clusters for evaluation metrics (all points may be noise or in one cluster).")

# -----------------------------
# 10. Save Results
# -----------------------------
