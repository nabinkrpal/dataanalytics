import numpy as np
arr = np.array([1, 2, 3, 4])
print("Mean:", np.mean(arr))

#

import pandas as pd
data = {'Name': ['A', 'B', 'C'], 'Marks': [85, 90, 95]}
df = pd.DataFrame(data)
print(df)

#

from scipy import stats
data = [2, 4, 6, 8]
print("Mean:", stats.tmean(data))

#
from sklearn.linear_model import LinearRegression
model = LinearRegression()

import matplotlib.pyplot as plt
plt.plot([1, 2, 3, 4], [10, 20, 25, 30])
plt.xlabel("X-axis")
plt.ylabel("Y-axis")
plt.title("Simple Line Plot")
plt.show()

import seaborn as sns
sns.set(style="darkgrid")
sns.lineplot(x=[1, 2, 3, 4], y=[10, 20, 0, 30])