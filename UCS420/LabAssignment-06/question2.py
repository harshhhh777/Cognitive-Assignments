import numpy as np

# rows = users, columns = days
steps = np.array([[5000, 6200, 7100],
                  [8000, 7500, 9000],
                  [4500, 5100, 4800],
                  [9000, 8500, 9500]])

print(f"(a) {'Total steps':14}: {steps.sum()}")
print(f"(b) {'Mean steps':14}: {steps.mean():.2f}")
print(f"(c) {'Maximum':14}: {steps.max()}")
print(f"    {'Minimum':14}: {steps.min()}")
print(f"(d) {'Per day':14}: {steps.sum(axis=0)}")
print(f"(e) {'Per user':14}: {steps.sum(axis=1)}")

# (f) argmax gives a flat index, unravel_index turns it into (row, column)
user, day = np.unravel_index(steps.argmax(), steps.shape)
print(f"(f) Max steps {steps[user, day]} -> user {user + 1}, day {day + 1} (index [{user}, {day}])")
