import pandas as pd 
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.decomposition import PCA

# Load dataset
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_cleaned_dataset.csv")

# 1. Null values check
print("Null values per column:/n", df.isnull().sum())

# 2. Outlier detection (IQR method)
outlier_counts = {}
for col in df.select_dtypes(include='number').columns:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5*IQR, Q3 + 1.5*IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)][col]
    outlier_counts[col] = len(outliers)

print("/nOutlier counts:")
for col, count in outlier_counts.items():
    if count > 0:
        print(f"{col}: {count}")

# 3. Clean categorical columns
df["gender"] = df["gender"].str.strip().str.title()
df["country"] = df["country"].str.strip().str.title()
df["device_type"] = df["device_type"].str.strip().str.title()
df["subscription_type"] = df["subscription_type"].str.strip().str.title()
df["marketing_source"] = df["marketing_source"].str.strip().str.title()

# Fix acronyms
df["device_type"] = df["device_type"].replace({"Ios":"iOS"})
df["country"] = df["country"].replace({"Uk":"UK", "Usa":"USA"})

print("✅ Categorical columns standardized")

  #One-Hot Encoding (directly as int)
multi_class_cols = ["gender","device_type","country", "subscription_type", "marketing_source"]
df = pd.get_dummies(df, columns=[c for c in multi_class_cols if c in df.columns],
                    drop_first=True, dtype=int)

print("✅ Encoding complete")


# Select numeric features for clustering (including age)
cluster_features = [
    "age", "sessions_per_week", "avg_session_duration_min", "daily_active_minutes",
    "feature_clicks_per_session", "notifications_opened_per_week", "in_app_search_count",
    "pages_viewed_per_session",   "days_since_last_login", "ads_clicked_last_30_days", "content_downloads",
    "social_shares", "rating_given", "account_age_days" 
    
]
   

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[cluster_features])
# Replace original numeric features with scaled values
df[cluster_features] = X_scaled
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

from sklearn.decomposition import PCA

pca = PCA(n_components=5)
pca.fit(df[cluster_features])
print("Explained variance ratios:", pca.explained_variance_ratio_)
pca = PCA(n_components=5)
pca.fit(df[cluster_features])

# Contribution of each feature to each component
loadings = pd.DataFrame(pca.components_, columns=cluster_features)
print(loadings.T)
low_var = df[cluster_features].var().sort_values()
print(low_var.head(5))  # candidates to drop
df.to_csv("C:/Users/manoj/Downloads/app_user_behavior_with_clusterd.csv", index = False)
print("csv_created")
