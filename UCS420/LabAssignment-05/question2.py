import numpy as np

# (a) reverse the array
arr = np.array([1, 2, 3, 6, 4, 5])
print("(a) Original:", arr)
print("    Reversed:", arr[::-1])

# (b) most frequent value(s) and their indices
x = np.array([1, 2, 3, 4, 5, 1, 2, 1, 1, 1])
y = np.array([1, 1, 1, 2, 3, 4, 2, 4, 3, 3])

for name, a in [("x", x), ("y", y)]:
    values, counts = np.unique(a, return_counts=True)
    print(f"(b) {name} = {a}")
    # more than one value can share the highest count (a tie)
    for value in values[counts == counts.max()]:
        print(f"    Most frequent value: {value} ({counts.max()} times), indices: {np.where(a == value)[0]}")
