# # Importing Libraries
# import pandas as pd
# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier, plot_tree
# from sklearn.metrics import accuracy_score, classification_report
# import matplotlib.pyplot as plt

# # Step 1: Load Dataset
# iris = load_iris()
# X = pd.DataFrame(iris.data, columns=iris.feature_names)
# y = pd.Series(iris.target, name='species')

# print("Dataset shape:", X.shape)
# print("\nFirst 5 rows:\n", X.head())

# # Step 2: Split Dataset into Training and Testing sets
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# # Step 3: Create and Train Decision Tree Model
# clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
# clf.fit(X_train, y_train)

# # Step 4: Make Predictions
# y_pred = clf.predict(X_test)

# # Step 5: Evaluate the Model
# print("\nAccuracy:", accuracy_score(y_test, y_pred))
# print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))

# # Step 6: Visualize the Decision Tree
# plt.figure(figsize=(12,8))
# plot_tree(clf, feature_names=iris.feature_names, class_names=iris.target_names, filled=True)
# plt.title("Decision Tree Classification - Iris Dataset")
# plt.show()

# Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Step 1: Load the dataset
# You can replace the CSV path with your actual file location
df = pd.read_csv("brain_size.csv")

print("First 5 rows of dataset:\n", df.head())

# Step 2: Select features and target
# Example: Predicting Gender from other numerical features

X = df[['Head Size(cm^3)', 'Brain Weight(grams)']]   # numerical features
y = df['Gender']  # target column
# Step 3: Split into train and test data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 4: Train Decision Tree model
model = DecisionTreeClassifier(criterion='entropy', random_state=42)
model.fit(X_train, y_train)

# Step 5: Make Predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate the Model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Visualize the Decision Tree
plt.figure(figsize=(10,6))
plot_tree(model, feature_names=X.columns, class_names=y.unique(), filled=True)
plt.title("Decision Tree - Brain Size Dataset")
plt.show()
