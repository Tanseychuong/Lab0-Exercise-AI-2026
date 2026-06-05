import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# creating arrays using numpy library

'''arr1 = np.array([1,2,3,4,5,6,6,7,7])
arr2 = np.zeros((2,5))
arr3 = np.ones((1,4))
arr4 = np.random.randn(2,7)
arr5 = np.range(0,10,2)
arr6 = np.linspace(0,5,1)

print(arr1.shape())
print(arr2.size())'''

# Creating arrays
arr1 = np.array([1, 2, 3, 4, 5])
arr2 = np.zeros((3, 4))          # 3x4 array of zeros
arr3 = np.ones((2, 3))           # 2x3 array of ones
arr4 = np.random.randn(3, 3)     # 3x3 random normal
arr5 = np.arange(0, 10, 2)       # [0, 2, 4, 6, 8]
arr6 = np.linspace(0, 1, 5)      # 5 evenly spaced values

print(f"Shape of arr2: {arr2.shape}")
print(f"Dimensions: {arr2.ndim}")
print(f"Data type: {arr3.dtype}")

arr = np.array([[1, 2, 3, 4],
                [5, 6, 7, 8],
                [9, 10, 11, 12]])

print(arr[0, 0])        # First element: 1
print(arr[:, 1])        # Second column: [2, 6, 10]
print(arr[1:3, 2:4])    # Rows 1-2, cols 2-3
print(arr[arr > 5])     # Boolean indexing: [6, 7, 8, 9, 10, 11, 12]


# Broadcasting example
matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])
vector = np.array([10, 20, 30])

# Broadcasting adds vector to each row
result = matrix + vector
print(result)
# [[11, 22, 33],
#  [14, 25, 36],
#  [17, 28, 39]]

# Normalization using broadcasting
data = np.random.randn(100, 5)
normalized = (data - data.mean(axis=0)) / data.std(axis=0)


A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

# Matrix multiplication
C = A @ B  # or np.matmul(A, B)

# Element-wise multiplication
D = A * B

# Transpose
A_T = A.T

# Inverse (requires square, non-singular matrix)
A_inv = np.linalg.inv(A)

# Determinant
det_A = np.linalg.det(A)

# Eigenvalues and eigenvectors
eigenvalues, eigenvectors = np.linalg.eig(A)
