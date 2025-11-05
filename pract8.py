import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules

np.random.seed(42)  

items = ['Bread', 'Butter', 'Jam', 'Milk', 'Eggs', 'Cheese', 'Tea', 'Coffee']
num_transactions = 421  
dataset = []
for _ in range(num_transactions):
    basket = np.random.choice([True, False], size=len(items), p=[0.4, 0.6])  
    dataset.append(basket)

df = pd.DataFrame(dataset, columns=items)

print("Dataset after one-hot encoding (first 5 rows):")
print(df.head())
print("\nTotal Transactions:", len(df))

frequent_itemsets = apriori(df, min_support=0.1, use_colnames=True)
print("\nFrequent Itemsets:")
print(frequent_itemsets.head(10))

rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]

print("\nAssociation Rules:")
print(rules.head(10))
