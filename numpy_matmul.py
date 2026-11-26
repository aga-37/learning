import numpy as np

A = np.array([[1, 2],
              [3, 4],
              [5, 6]])
B = np.array([[1, 0, 1],
              [0, 1, 1]])

print("A shape:", A.shape)
print("B shape:", B.shape)
print("A:\n", A)
print("B:\n", B)

C = A @ B
print("\nA @ B shape:", C.shape)
print("A @ B:\n", C)

D = np.dot(A, B)
print("\nnp.dot equals @:", np.allclose(C, D))

X = np.array([[1, 2], [3, 4]])
Y = np.array([[10, 20], [30, 40]])
print("\nX * Y:\n", X * Y)
print("X @ Y:\n", X @ Y)

print("\nA.T shape:", A.T.shape)
print("A.T:\n", A.T)

try:
    bad = A @ A
except ValueError as e:
    print("\nValueError:", e)

batch = np.random.randn(5, 3)
W = np.random.randn(3, 4)
out = batch @ W
print("\nbatch:", batch.shape, "W:", W.shape, "out:", out.shape)
