import numpy as np

temperature = np.array([25, 28, 31, 35, 38, 27, 33, 40])
print("Readings          :", temperature)

# (a) add the +2 degree sensor error to every reading
corrected = temperature + 2
print("(a) Corrected (C) :", corrected)

# (b) Celsius to Fahrenheit: F = 9/5 * C + 32
fahrenheit = corrected * 9 / 5 + 32
print("(b) Fahrenheit    :", fahrenheit)

# (c) readings greater than 32 C
above = corrected[corrected > 32]
print("(c) Above 32 C    :", above)

# (d) how many readings exceed 32 C
print("(d) Count > 32 C  :", np.sum(corrected > 32))

# (e)
print("\n(e) Vectorization applies one operation to the whole array at once in fast compiled C code,")
print("    and Boolean indexing filters with a True/False mask in one step, so there is no slow")
print("    Python loop, the code is shorter, and it scales much better to large datasets.")
