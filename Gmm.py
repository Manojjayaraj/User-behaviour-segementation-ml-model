import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# -----------------------------
# 1. Load the preprocessed dataset (scaled + encoded)
# -----------------------------
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_with_scaled.csv")

# Exclude ID if present
X = df.drop(columns=["user_id"], errors="ignore")

# -----------------------------
# 2. Fit Gaussian Mixture Model
# -----------------------------
# Choose number of clusters (same as KMeans for comparison, e.g., 3)
gmm = GaussianMixture(n_components=3, random_state=42)
df["cluster"] = gmm.fit_predict(X)

print("✅ Cluster labels assigned (GMM)")

# -----------------------------
# 3. Cluster Profiles
# -----------------------------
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

# -----------------------------
# 4. Cluster Evaluation Metrics
# -----------------------------
labels = df["cluster"].values

if len(set(labels)) > 1:
    silhouette = silhouette_score(X, labels)
    dbi = davies_bouldin_score(X, labels)
    chi = calinski_harabasz_score(X, labels)

    print("/nCluster Evaluation Metrics (GMM):")
    print(f"Silhouette Score: {silhouette:.3f}")
    print(f"Davies–Bouldin Index: {dbi:.3f}")
    print(f"Calinski–Harabasz Index: {chi:.3f}")
else:
    print("/n⚠️ Not enough valid clusters for evaluation metrics.")

# -----------------------------
# 5. Save Results
# -----------------------------
df.to_csv("C:/Users/manoj/Downloads/app_user_behavior_clustered_gmm.csv", index=False)
df.to_excel("C:/Users/manoj/Downloads/app_user_behavior_clustered_gmm.xlsx", index=False)

print("🎯 Final dataset with GMM cluster labels saved")
