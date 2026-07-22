import numpy as np

A = np.array([20,5,90])

B = np.array([22,4,80])

print(A + B)
print(A - B)

print(5 * np.array([2,4,6]))

features = np.array([8,9,7])

weights = np.array([0.5,0.3,0.2])

print(np.dot(features, weights))

A = np.array([
    [1,2],
    [3,4]
])

B = np.array([
    [5,6],
    [7,8]
])

print(np.matmul(A,B))