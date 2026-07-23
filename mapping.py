import pandas as pd
import openpyxl

# -----------------------------
# 1. Load the clustered dataset (already has 'cluster' column from KMeans)
# -----------------------------
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_with_clusterdmodel2_.csv")

# -----------------------------
# 2. Define Business Actions per Cluster
# -----------------------------
cluster_mapping = {
    0: "High-value customers → Loyalty & premium offers",
    1: "Low-engagement / At-risk → Retention campaigns",
    2: "Moderate users → Personalized engagement strategies",
    3: "New/occasional users → Awareness & onboarding"
}

# -----------------------------
# 3. Map Clusters to Actions
# -----------------------------
df["cluster_action"] = df["cluster"].map(cluster_mapping)

print("/nCluster-to-Business Action Mapping:")
for cluster_id, action in cluster_mapping.items():
    print(f"Cluster {cluster_id}: {action}")

# -----------------------------
# 4. Save Results
# -----------------------------
df.to_csv("C:/Users/manoj/Downloads/app_user_behavior_clustered_mapped.csv", index=False)
df.to_excel("C:/Users/manoj/Downloads/app_user_behavior_clustered_with_mapped.xlsx", index = False)
print("/n🎯 Final dataset with cluster labels and mapped actions saved")
