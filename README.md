DATA ANALYTICS PRACTICALS - README

*OVERVIEW:
This folder contains Python programs for Data Analytics practicals using various datasets such as:

brain_size.csv

pima_diabetes.csv

iris.csv

synthetic transaction dataset (for Apriori Algorithm)

Each program demonstrates a key concept in data analytics and machine learning such as:

Data preprocessing (handling missing values, normalization, binning)

Regression (Linear, Logistic)

Classification (Decision Tree, KNN)

Clustering (K-Means)

Association Rule Mining (Apriori)

Visualization (Matplotlib, Seaborn)

Basic matrix operations using NumPy


*SETUP INSTRUCTIONS

Install Python (version 3.8 or above)
To check version:
python --version

(Optional) Create a virtual environment:
python -m venv env


*Activate it:
Windows: env\Scripts\activate
macOS/Linux: source env/bin/activate


*Install required libraries:
pip install numpy pandas matplotlib seaborn scikit-learn mlxtend scipy


*LIBRARIES USED

NumPy - For matrix operations and numerical calculations
Pandas - For data manipulation and analysis
Matplotlib - For data visualization
Seaborn - For statistical plots
Scikit-learn (sklearn)- For machine learning algorithms (Regression, Classification, Clustering)
Mlxtend - For Apriori Algorithm (Association Rule Mining)
SciPy - For statistical and correlation analysis


*PROGRAMS INCLUDED

Linear Algebra on Matrices (NumPy)

Data Exploration and Visualization (brain_size.csv)

Correlation and Pair Plot (pima_diabetes.csv)

Data Preprocessing (Handling Missing Values, Normalization, Binning)

Regression Models (Linear, Logistic)

Apriori Algorithm (Association Rule Mining)

K-Nearest Neighbors (KNN) using Iris Dataset

K-Means Clustering (Diabetes Dataset)

Decision Tree Classification (brain_size.csv)


*HOW TO RUN A PROGRAM

Open Command Prompt or Terminal.

Navigate to the folder where your .py files are stored.

Run a specific program using:
python filename.py

Example:
python apriori_algorithm.py
python kmeans_clustering.py


*TIPS

Keep all required CSV files (datasets) in the same folder as the Python files.

If you encounter a "ModuleNotFoundError", install the missing library using:
pip install <library_name>

Use VS Code or Jupyter Notebook for better code execution and visualization.

If you get a warning, you can safely ignore it unless it stops execution.
