"""
UCS420: Cognitive Computing - Assignment 2
Q2. Tuples
Name: Harsh Sonkar | Roll No: 1024170035 | Branch: CSE
"""

ROLL_NO = 1024170035

# List L from Q1: each digit of the roll number multiplied by 10
digits = [int(d) for d in str(ROLL_NO)]
L = [d * 10 for d in digits]

# Tuple of the first 8 values of L
scores = tuple(L[:8])
print("scores =", scores)

# i. Highest score + index, lowest score + count
highest = max(scores)
lowest = min(scores)
print(f"i.   Highest score = {highest} at index {scores.index(highest)}")
print(f"     Lowest score  = {lowest}, appears {scores.count(lowest)} time(s)")

# ii. Reverse the tuple and return a list
# Tuples are immutable, so they have no in-place reverse(); we create a new reversed object instead.
reversed_scores = list(reversed(scores))   # same as list(scores[::-1])
print("ii.  Reversed (as list):", reversed_scores)

# iii. Search for a user-entered score
try:
    user_score = int(input("iii. Enter a score to search: "))
    if user_score in scores:
        print(f"     {user_score} first occurs at index {scores.index(user_score)}")
    else:
        print(f"     {user_score} is not present in the tuple")
except ValueError:
    print("     Invalid input - please enter a whole number")

# iv. Attempt to modify a tuple element
try:
    scores[0] = 100
except TypeError as e:
    print("iv.  Error raised:", type(e).__name__, "-", e)
    # Tuples are immutable, so item assignment is not allowed; a list is mutable, so L[0] = 100 would work.

# v. Unpacking with *
first, second, *rest = scores
print(f"v.   first = {first}, second = {second}, rest = {rest}")
