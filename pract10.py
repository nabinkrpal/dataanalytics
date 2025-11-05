import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# Step 1: Load dataset
data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)

print("Shape of dataset:", X.shape)
print("First 5 rows:\n", X.head())

# Step 2: Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 3: Apply K-Means Clustering
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

# Step 4: Add cluster labels to the dataset
X['Cluster'] = kmeans.labels_

# Step 5: Print cluster centers and results
print("\nCluster Centers (Standardized):")
print(kmeans.cluster_centers_)

print("\nCluster Labels Count:")
print(X['Cluster'].value_counts())

print("\nFirst 10 rows with Cluster labels:")
print(X.head(10))
