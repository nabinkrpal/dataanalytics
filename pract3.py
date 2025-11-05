# Datatypes Example
integer_var = 10
float_var = 10.5
string_var = "Hello, Python!"
list_var = [1, 2, 3, 4]
tuple_var = (5, 6, 7)
set_var = {8, 9, 10}
dict_var = {"name": "Nabin", "age": 22}

print("Integer:", integer_var)
print("Float:", float_var)
print("String:", string_var)
print("List:", list_var)
print("Tuple:", tuple_var)
print("Set:", set_var)
print("Dictionary:", dict_var)



print("#")


a, b = 15, 4

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)
print("Floor Division:", a // b)
print("Modulus:", a % b)
print("Exponent:", a ** b)

print("\nComparison Operators:")
print("a > b:", a > b)
print("a == b:", a == b)
print("a != b:", a != b)

print("\nLogical Operators:")
x, y = True, False
print("x and y:", x and y)
print("x or y:", x or y)
print("not x:", not x)

print("#")

print("For Loop Example:")
for i in range(5):
    print("Iteration:", i)

print("\nWhile Loop Example:")
i = 0
while i < 5:
    print("Count:", i)
    i += 1

print("#")
import numpy as np

data = [10, 20, 30, 40, 50]

mean = np.mean(data)
median = np.median(data)
std_dev = np.std(data)

print("Data:", data)
print("Mean:", mean)
print("Median:", median)
print("Standard Deviation:", std_dev)

print("#")

import numpy as np
# Creating a 2D array (matrix)
arr = np.array([[1, 2, 3],[4, 5, 6]])
print("Matrix:\n", arr)
print("Shape:", arr.shape)        # (rows, columns)
print("Dimensions:", arr.ndim)    # 2 → 2D matrix

print("#")
zeros_matrix = np.zeros((3, 3))
ones_matrix = np.ones((2, 4))
print("\nZeros Matrix:\n", zeros_matrix)
print("Ones Matrix:\n", ones_matrix)

print("#")
reshaped = arr.reshape(3, 2)   # change shape to 3x2
flattened = arr.flatten()      # convert 2D → 1D

print("\nReshaped (3x2):\n", reshaped)
print("Flattened Array:", flattened)

print("#")
arr2 = np.array([[7, 8, 9],[10, 11, 12]])
print("#")
vertical_append = np.vstack((arr, arr2))    
horizontal_append = np.hstack((arr, arr2))  
print("\nVertically Appended:\n", vertical_append)
print("Horizontally Appended:\n", horizontal_append)
print("#")
print("\nOriginal Array:\n", arr)
print("Element at (0,1):", arr[0, 1])     # element from row 0, column 1
print("First Row:", arr[0])               # row indexing
print("Second Column:", arr[:, 1])
print("#")
print("\nStatistical Functions on Array:")
print("Minimum:", np.min(arr))
print("Maximum:", np.max(arr))
print("Mean:", np.mean(arr))
print("Median:", np.median(arr))
print("Standard Deviation:", np.std(arr))
print("#")
A = np.array([[1, 2],[3, 4]])
B = np.array([[5, 6],[7, 8]])
dot_product = np.dot(A, B)
matrix_product = A @ B  
print("Matrix A:\n", A)
print("Matrix B:\n", B)
print("\nDot Product:\n", dot_product)
print("Matrix Product (@ operator):\n", matrix_product)
print("#")
A = np.array([[1, 2],[3, 4]])
eigenvalues, eigenvectors = np.linalg.eig(A)
print("\nEigenvalues:", eigenvalues)
print("Eigenvectors:\n", eigenvectors)

print("#")
# Coefficient matrix
coeff = np.array([[3, 1],[1, 2]])
const = np.array([9, 8])
solution = np.linalg.solve(coeff, const)
print("\nSolution of linear equations:")
print("x0 =", solution[0])
print("x1 =", solution[1])

print("#")
inverse_matrix = np.linalg.inv(A)
A = np.array([[1, 2],[3, 4]])
print("\nInverse of matrix A:\n", inverse_matrix)
print("#")
rank = np.linalg.matrix_rank(A)
print("\nRank of Matrix A:", rank)

print("#")
determinant = np.linalg.det(A)
print("\nDeterminant of Matrix A:", determinant)
