import pandas as pd
import openpyxl
df = pd.read_csv("C:/Users/manoj/Downloads/app_user_behavior_dataset.csv")
null_values = df.isnull().sum()
print(null_values)
columns = df.columns
# outlier_detection
outlier_counts = {}
for col in df.select_dtypes(include='number').columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
    outlier_counts[col] = len(outliers)

   # Print only column name and outlier count
for col, count in outlier_counts.items():
    print(f"{col}: {count}")
#impute_null_values 
if "rating_given" in df.columns :
    df["rating_given"] = df["rating_given"].fillna(df["rating_given"].median())

#capping_outliers 
cols_to_cap = [
    "avg_session_duration_min", "daily_active_minutes",
    "feature_clicks_per_session", "notifications_opened_per_week",
    "in_app_search_count", "crash_events_last_30_days",
    "support_tickets_raised", "ads_clicked_last_30_days",
    "content_downloads", "social_shares", "rating_given",
    "engagement_score"
]

for col in cols_to_cap:
    if col in df.columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df[col] = df[col].clip(lower, upper)
        print(f"{col}: Outliers capped")

print("✅ All specified columns processed")

df.to_csv("C:/Users/manoj/Downloads/app_user_behavior_cleaned_dataset.csv")
print("csv_created")

