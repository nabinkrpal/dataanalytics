# Linear Regression Example
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Create dataset
data = pd.DataFrame({
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Marks': [20, 25, 35, 40, 45, 50, 60, 65, 70, 85]
})

print("Original Data:")
print(data)

# Split into X and Y
X = data[['Hours_Studied']]
Y = data['Marks']

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Create model
model = LinearRegression()
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)

# Coefficients
print("\nIntercept:", model.intercept_)
print("Slope (Coefficient):", model.coef_[0])

# Compare predicted vs actual
result = pd.DataFrame({'Actual': Y_test, 'Predicted': Y_pred})
print("\nPredicted vs Actual:\n", result)

# Plot
plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Best Fit Line')
plt.xlabel('Hours Studied')
plt.ylabel('Marks')
plt.legend()
plt.title('Linear Regression')
plt.show()
