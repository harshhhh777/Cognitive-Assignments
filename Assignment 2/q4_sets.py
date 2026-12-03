"""
UCS420: Cognitive Computing - Assignment 2
Q4. Sets
Name: Harsh Sonkar | Roll No: 1024170035 | Branch: CSE
"""

ROLL_NO = 1024170035

# Same digits of the roll number as Q1 (before multiplying by 10).
# Sets automatically drop duplicate values.
digits = [int(d) for d in str(ROLL_NO)]
A = {d * 7 for d in digits}
B = {d * 9 for d in digits}
print("A =", A)
print("B =", B)

# vi. Union
print("vi.   A | B  =", A.union(B))

# vii. Intersection
print("vii.  A & B  =", A.intersection(B))

# viii. Differences
print("viii. A - B  =", A.difference(B))
print("      B - A  =", B.difference(A))
# difference() keeps elements only in ONE chosen set; symmetric_difference() keeps elements in EITHER set but not both.

# ix. Symmetric difference
print("ix.   A ^ B  =", A.symmetric_difference(B))

# x. Subset / superset
print("x.    A is subset of B?  ", A.issubset(B))
print("      B is superset of A?", B.issuperset(A))

# xi. discard() a user-entered value
try:
    X = int(input("xi.   Enter a value X to remove from A: "))
    A.discard(X)
    # discard() does nothing if X is absent, whereas remove() raises a KeyError and would crash the program.
    print("      A after discard:", A)
except ValueError:
    print("      Invalid input - please enter a whole number")
