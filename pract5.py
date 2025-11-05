# Import required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# Step a) Load and describe the data
# url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
# columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
#            'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
# data = pd.read_csv(url, names=columns)

data = pd.read_csv("Pima_Indians_Diabetes_Dataset.csv")

# Display first few rows
print("First 5 rows of the dataset:\n", data.head())

# Basic info and summary
print("\nDataset Info:")
print(data.info())
print("\nStatistical Summary:")
print(data.describe())

print("a) Identify missing or outlier data")
# In this dataset, missing values are often represented as 0
missing_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
print("\nCount of 0s (potential missing values):")
print((data[missing_cols] == 0).sum())

print("b) Correlation matrix")
corr = data.corr()
print("\nCorrelation Matrix:\n", corr)

print("c) Visualization of correlation matrix")
plt.figure(figsize=(10,6))
sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Matrix - Pima Indians Diabetes Dataset")
plt.show()

# Optional: Detect outliers using Z-score method
z_scores = np.abs(stats.zscore(data.select_dtypes(include=[np.number])))
outliers = (z_scores > 3).sum()
print("\nOutliers detected per column (Z > 3):")
print(outliers)
