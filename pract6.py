import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, KBinsDiscretizer

# Load dataset
data = pd.read_csv("Pima_Indians_Diabetes_Dataset.csv")

print("\nOriginal Data (First 5 rows):")
print(data.head())

# Replace zeros with NaN for columns where 0 is not a valid value
data[["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]] = \
data[["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]].replace(0, np.nan)

print("\nMissing Values in Each Column:")
print(data.isnull().sum())

# a) Remove rows/attributes with missing values
print("\n(a) Removing rows with missing values:")
data_removed = data.dropna()
print(data_removed.head())
print("Shape after removal:", data_removed.shape)

# b) Replace missing values with Mean or Mode
print("\n(b) Replacing missing values with Mean or Mode:")
data_imputed = data.copy()
data_imputed["Glucose"] = data_imputed["Glucose"].fillna(data_imputed["Glucose"].mean())
data_imputed["BloodPressure"] = data_imputed["BloodPressure"].fillna(data_imputed["BloodPressure"].mean())
data_imputed["SkinThickness"] = data_imputed["SkinThickness"].fillna(data_imputed["SkinThickness"].mean())
data_imputed["Insulin"] = data_imputed["Insulin"].fillna(data_imputed["Insulin"].mean())
data_imputed["BMI"] = data_imputed["BMI"].fillna(data_imputed["BMI"].mean())
print("Missing values after imputation:\n", data_imputed.isnull().sum())

print("\n c) Discretization (Binning) and normalization (MinMaxScaler) ")
# Discretization (Binning)
print("\nDiscretization (Binning) Example:")
binner = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform')
data_imputed['Age_binned'] = binner.fit_transform(data_imputed[['Age']])
print(data_imputed[['Age', 'Age_binned']].head())

# Normalization using MinMaxScaler
print("\nNormalization using MinMaxScaler:")
scaler = MinMaxScaler()
normalized_data = data_imputed.copy()
normalized_data[['Glucose', 'BMI', 'Age']] = scaler.fit_transform(data_imputed[['Glucose', 'BMI', 'Age']])
print(normalized_data[['Glucose', 'BMI', 'Age']].head())
