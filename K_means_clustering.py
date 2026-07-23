import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA


# Load the preprocessed dataset (scaled + encoded)
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_with_clusterd.csv")

# -----------------------------
# 6. Clustering Model Selection
# -----------------------------
X = df.drop(columns=["user_id"], errors="ignore")  # exclude ID if present

# -----------------------------
# 7. Optimal Cluster Identification (Elbow Method)
# -----------------------------
wcss = []
K_range = range(1, 11)  # test k from 1 to 10

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)  # inertia = WCSS

plt.plot(K_range, wcss, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS (Inertia)")
plt.title("Elbow Method for Optimal k")
plt.show()

# 👉 After plotting, visually inspect the "elbow point"
optimal_k = 4  # <-- replace with the elbow point you observe

# -----------------------------
# 8. Cluster Assignment
# -----------------------------
kmeans = KMeans(n_clusters=optimal_k, random_state=42)
df["cluster"] = kmeans.fit_predict(X)

print("✅ Cluster labels assigned")

# -----------------------------
# 9. Cluster-Level User Identification & Profiling
# -----------------------------
# Group users by cluster
if "user_id" in df.columns:
    cluster_profiles = df.groupby("cluster")["user_id"].apply(list)
else:
    cluster_profiles = df.groupby("cluster").size()

print("/nCluster Profiles:")
print(cluster_profiles)

# Optional: summary statistics per cluster
cluster_summary = df.groupby("cluster").mean()
print("/nCluster Summary (average feature values per cluster):")
print(cluster_summary)
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# After fitting KMeans
labels = df["cluster"].values




# Silhouette Score (range -1 to +1, higher is better)
silhouette = silhouette_score(X, labels)

# Davies–Bouldin Index (lower is better)
dbi = davies_bouldin_score(X, labels)

# Calinski–Harabasz Index (higher is better)
chi = calinski_harabasz_score(X, labels)

print("/nCluster Evaluation Metrics:")
print(f"Silhouette Score: {silhouette:.3f}")
print(f"Davies–Bouldin Index: {dbi:.3f}")
print(f"Calinski–Harabasz Index: {chi:.3f}")
df.to_csv("C:/Users/manoj/Downloads/app_user_behavior_with_clusterdmodel2_.csv",index = False)
print("file_created")