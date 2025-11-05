# Logistic Regression Example
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import numpy as np

# Create dataset
data = pd.DataFrame({
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Passed': [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
})

print("Original Data:")
print(data)

# Split into X and Y
X = data[['Hours_Studied']]
Y = data['Passed']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42)

# Create model
model = LogisticRegression()
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)
print("\nPredicted vs Actual:")
print(pd.DataFrame({'Actual': Y_test, 'Predicted': Y_pred}))

# Visualization
X_range = np.linspace(0, 10, 100).reshape(-1, 1)
Y_prob = model.predict_proba(X_range)[:, 1]

plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X_range, Y_prob, color='red', label='Logistic Curve')
plt.xlabel('Hours Studied')
plt.ylabel('Probability of Passing')
plt.title('Logistic Regression')
plt.legend()
plt.show()
