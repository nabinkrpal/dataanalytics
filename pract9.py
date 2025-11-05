# K-Nearest Neighbors (KNN) from scratch using Iris Dataset

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from collections import Counter

# Load Iris Dataset
iris = load_iris()
X = iris.data  # features: sepal length, sepal width, petal length, petal width
y = iris.target  # labels: 0 - setosa, 1 - versicolor, 2 - virginica
labels = iris.target_names

# Combine features and labels into a DataFrame for easy visualization
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = [labels[i] for i in y]

print("First 5 rows of the Iris dataset:")
print(df.head())

# ------------------------------
# (a) Calculate Euclidean Distance
# ------------------------------
def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))

# Example: distance between first two samples
print("\n(a) Euclidean Distance between first two samples:")
print(euclidean_distance(X[0], X[1]))

# ------------------------------
# (b) Get Nearest Neighbors
# ------------------------------
def get_neighbors(X_train, y_train, test_sample, k=3):
    distances = []
    for i, x_train in enumerate(X_train):
        dist = euclidean_distance(test_sample, x_train)
        distances.append((dist, y_train[i]))
    distances.sort(key=lambda x: x[0])  # sort by distance
    neighbors = [label for (_, label) in distances[:k]]
    return neighbors

# Example: Get 3 nearest neighbors for the first test sample
print("\n(b) 3 Nearest Neighbors for the first sample:")
neighbors = get_neighbors(X, y, X[0], k=3)
print([labels[n] for n in neighbors])

# ------------------------------
# (c) Make Predictions
# ------------------------------
def predict(X_train, y_train, X_test, k=3):
    predictions = []
    for test_sample in X_test:
        neighbors = get_neighbors(X_train, y_train, test_sample, k)
        most_common = Counter(neighbors).most_common(1)[0][0]
        predictions.append(most_common)
    return np.array(predictions)

# Split manually: 80% training, 20% testing
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Predict
y_pred = predict(X_train, y_train, X_test, k=5)

# Evaluate accuracy
accuracy = np.mean(y_pred == y_test)
print("\n(c) Predictions completed.")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Show sample predictions
print("\nSample Predictions (First 10):")
for i in range(10):
    print(f"Actual: {labels[y_test[i]]:<10}  Predicted: {labels[y_pred[i]]}")
