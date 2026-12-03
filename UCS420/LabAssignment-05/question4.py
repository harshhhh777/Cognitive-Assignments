import numpy as np

harsh_sonkar = np.linspace(10, 100, 25)
print("harsh_sonkar =", harsh_sonkar)

print(f"  {'Dimensions':14}: {harsh_sonkar.ndim}")
print(f"  {'Shape':14}: {harsh_sonkar.shape}")
print(f"  {'Total elements':14}: {harsh_sonkar.size}")
print(f"  {'Data type':14}: {harsh_sonkar.dtype}")
print(f"  {'Total bytes':14}: {harsh_sonkar.nbytes}")

# transpose using reshape(): row vector (1 x 25) -> column vector (25 x 1)
row = harsh_sonkar.reshape(1, 25)
transposed = row.reshape(25, 1)
print("\nTranspose using reshape(), shape:", transposed.shape)
print(transposed)

# .T on a 1-D array does nothing, it only works once the array is 2-D
print("\nharsh_sonkar.T shape:", harsh_sonkar.T.shape)
print("row.T shape         :", row.T.shape)
print("Same result as reshape():", np.array_equal(row.T, transposed))
