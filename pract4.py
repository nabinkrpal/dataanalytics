# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt

print("a) Loading data from CSV file")
data = pd.read_csv("brain_size.csv")

# Display first few rows
print("First 5 rows of dataset:\n", data.head())

print("b) Compute basic statistics of given data")
print("\nShape of the dataset:", data.shape)
print("Number of columns:", len(data.columns))
print("\nMean of numerical columns:\n", data.mean(numeric_only=True))

print("c) Splitting a data frame based on categorical variable (e.g., 'Gender')")
if 'Gender' in data.columns:
    grouped_data = data.groupby('Gender')
    print("\nData split based on Gender:\n")
    for gender, group in grouped_data:
        print(f"\n--- {gender} ---")
        print(group.head())

print("d) Visualize data using Scatter plot (e.g., Brain Weight vs Head Size)")
if 'Brain Weight(grams)' in data.columns and 'Head Size(cm^3)' in data.columns:
    plt.figure(figsize=(7,5))
    plt.scatter(data['Head Size(cm^3)'], data['Brain Weight(grams)'], color='purple', alpha=0.6)
    plt.title("Scatter Plot: Brain Weight vs Head Size")
    plt.xlabel("Head Size (cm³)")
    plt.ylabel("Brain Weight (grams)")
    plt.grid(True)
    plt.show()
else:
    print("\nScatter plot columns not found in dataset.")
