import pandas as pd
import numpy as np
import io
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Function to correctly load the cleaned data
def load_cleaned_data(filename):
    with open(filename, 'r', encoding='latin1') as f:
        lines = f.readlines()
    header_idx = -1
    for idx, line in enumerate(lines):
        if 'CustomerID' in line:
            header_idx = idx
            break
    if header_idx != -1:
        header_line = lines[header_idx]
        header_line = header_line[header_line.index('CustomerID'):].strip()
        data_lines = [header_line] + [l.strip() for l in lines[header_idx+1:] if l.strip()]
        return pd.read_csv(io.StringIO('\n'.join(data_lines)))
    return None

# Load dataset and clean column names
df = load_cleaned_data("CLEANED_DATA.csv")
df.columns = [c.replace('\\', '') for c in df.columns]

# Clean up repetitive headers and force numeric conversion
df_clean = df[df['Age'] != 'Age'].copy()
for col in df_clean.columns:
    if col != 'CustomerID':
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
df_clean = df_clean.dropna()

# =======================================================
# ALGORITHM 1: Classification via Logistic Regression
# =======================================================
print("=======================================================")
print("ALGORITHM 1: CLASSIFICATION (LOGISTIC REGRESSION)")
print("=======================================================")

X = df_clean.drop(columns=['CustomerID', 'Conversion'])
y = df_clean['Conversion']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred = log_model.predict(X_test)

print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred))
print("--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))
print("\n" + "="*55 + "\n")

# =======================================================
# ALGORITHM 2: Clustering via K-Means
# =======================================================
print("=======================================================")
print("ALGORITHM 2: CLUSTERING (K-MEANS)")
print("=======================================================")

# Selecting key behavior and demographic features for profiling
features_for_clustering = ['Age', 'Income', 'TimeOnSite', 'WebsiteVisits', 'AdSpend']
X_clustering = df_clean[features_for_clustering]

# Apply K-Means with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean['Cluster'] = kmeans.fit_predict(X_clustering)

# Evaluate clustering quality using Silhouette Score (sampled for speed)
sample_data = X_clustering.sample(n=min(2000, len(X_clustering)), random_state=42)
sample_labels = df_clean.loc[sample_data.index, 'Cluster']
sil_score = silhouette_score(sample_data, sample_labels)

print(f"Silhouette Score (Cluster Quality): {sil_score:.4f}")
print("\n--- Customer Distribution Across Clusters ---")
print(df_clean['Cluster'].value_counts())

print("\n--- Profile Analysis: Mean Feature Values Per Cluster ---")
summary = df_clean.groupby('Cluster')[features_for_clustering].mean()
print(summary)