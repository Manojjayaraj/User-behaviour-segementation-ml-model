import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1. Load the clustered dataset
# -----------------------------
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_clustered_mapped.csv")

# -----------------------------
# 2. High-Value Customers (Engagement Score Distribution)
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x="cluster", y="engagement_score", data=df)
plt.title("Engagement Score Distribution by Cluster")
plt.xlabel("Cluster")
plt.ylabel("Engagement Score")
plt.show()

# -----------------------------
# 3. Low-Engagement / At-Risk Customers (Daily Active Minutes)
# -----------------------------
avg_minutes = df.groupby("cluster")["daily_active_minutes"].mean().reset_index()
plt.figure(figsize=(8,5))
sns.barplot(x="cluster", y="daily_active_minutes", data=avg_minutes)
plt.title("Average Daily Active Minutes per Cluster")
plt.xlabel("Cluster")
plt.ylabel("Daily Active Minutes")
plt.show()

# -----------------------------
# 4. Personalized Engagement (Feature Clicks Heatmap)
# -----------------------------
feature_cols = ["feature_clicks_per_session", "notifications_opened_per_week", "in_app_search_count"]
cluster_features = df.groupby("cluster")[feature_cols].mean()

plt.figure(figsize=(6,4))
sns.heatmap(cluster_features, annot=True, cmap="Blues")
plt.title("Feature Engagement by Cluster")
plt.show()

# -----------------------------
# 5. Marketing Decisions (Cluster Proportions)
# -----------------------------
cluster_counts = df["cluster"].value_counts()
plt.figure(figsize=(6,6))
plt.pie(cluster_counts, labels=cluster_counts.index, autopct="%1.1f%%", startangle=90)
plt.title("Customer Distribution by Cluster")
plt.show()

# -----------------------------
# 6. Customer-Level Targeting (Session Duration vs Engagement Score)
# -----------------------------
plt.figure(figsize=(8,6))
sns.scatterplot(x="avg_session_duration_min", y="engagement_score", hue="cluster", data=df, palette="Set2")
plt.title("Session Duration vs Engagement Score by Cluster")
plt.xlabel("Avg Session Duration (min)")
plt.ylabel("Engagement Score")
plt.show()
