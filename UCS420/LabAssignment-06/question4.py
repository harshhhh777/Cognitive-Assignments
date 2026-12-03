import numpy as np

# columns: sleep hours, activity level, stress level
X = np.array([[6, 70, 3],
              [5, 50, 6],
              [8, 80, 2],
              [4, 30, 8]])
y = np.array([40, 65, 30, 85])

# (a)
print(f"(a) shape: {X.shape}, ndim: {X.ndim}")

# (b) transpose: rows become features, columns become users
print("(b) X.T =\n", X.T)
print("    Each row of X.T now holds one feature (sleep, activity, stress) for all 4 users.")

# (c)
XtX = X.T @ X
print("(c) X.T @ X =\n", XtX)

# (d) inverse exists only if the determinant is not zero
det = np.linalg.det(XtX)
print(f"(d) det(X.T @ X) = {det:.2f}")
XtX_inv = np.linalg.inv(XtX)
print("    inverse =\n", XtX_inv)

# (e) OLS: beta = (X^T X)^-1 X^T y
beta = XtX_inv @ X.T @ y
print("(e) beta =", beta)

# (f)
features = ["Sleep hours", "Activity level", "Stress level"]
print("(f) Each coefficient is the change in assistance score for a 1-unit increase in that feature:")
for name, b in zip(features, beta):
    print(f"    {name:15}: {b:+.4f}")
print("    Stress has by far the largest weight, so it drives the score the most: more stress means")
print("    the user needs more assistance. Sleep has a small negative effect. (No intercept term is used.)")

# (g)
new_user = np.array([5, 40, 7])
print(f"(g) Predicted assistance score for {new_user}: {new_user @ beta:.2f}")
