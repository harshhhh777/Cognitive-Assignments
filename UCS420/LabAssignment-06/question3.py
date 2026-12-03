import numpy as np

# (a)
original = np.array([1, 2, 3, 4, 5, 6])
print("(a) original:", original)

# (b) slice from index 1 to 4
subset = original[1:5]
print("(b) subset  :", subset)

# (c) a slice is a view, so changing it also changes original
subset[0] = 999
print("(c) original:", original)
print("    subset  :", subset)

# (d) .copy() makes a separate array
copied = original[1:5].copy()
copied[0] = 500
print("(d) original:", original)
print("    copied  :", copied)

# (e)
matrix = np.arange(1, 13).reshape(3, 4)
print("(e) matrix:\n", matrix)

# (f)
print("(f) First row         :", matrix[0])
print("    Last row          :", matrix[-1])
print("    Second column     :", matrix[:, 1])
print("    Rows 1-2, cols 2-3:\n", matrix[1:3, 2:4])

# (g)
flat = matrix.flatten()
rav = matrix.ravel()
print("(g) flatten():", flat)
print("    ravel()  :", rav)

# (h) ravel() returns a view when it can, so the matrix changes
rav[0] = 100
print("(h) After rav[0] = 100, matrix:\n", matrix)

# (i) flatten() always returns a copy, so the matrix does not change
flat[1] = 200
print("(i) After flat[1] = 200, matrix:\n", matrix)

# (j)
print(f"(j) {'shape':6}: {matrix.shape}")
print(f"    {'ndim':6}: {matrix.ndim}")
print(f"    {'size':6}: {matrix.size}")
print(f"    {'dtype':6}: {matrix.dtype}")
