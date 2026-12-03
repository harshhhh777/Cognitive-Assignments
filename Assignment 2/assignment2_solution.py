"""
UCS420: Cognitive Computing
Assignment 2 - Python Data Structures (Lists, Tuples, Sets, Dictionaries)

Name    : Harsh Sonkar
Roll No : 1024170035
Branch  : CSE
"""

import random
from collections import Counter

ROLL_NO = 1024170035


# =====================================================================
# Q1. Lists
# =====================================================================
print("=" * 60)
print("Q1. LISTS")
print("=" * 60)

digits = [int(d) for d in str(ROLL_NO)]
L = [d * 10 for d in digits]

# i. Print L
print("i.   L =", L)

# ii. append() and insert()
L.append(55)
# append() added 55 at the END of the list, so the length grew from 10 to 11.
print("ii.  After append(55):    ", L)

L.insert(2, 15)
# insert(2, 15) placed 15 at index 2; elements that were at index 2 onwards shifted one place right.
print("     After insert(2, 15): ", L)

# iii. remove() and pop()
L.remove(55)          # removes the first occurrence of the VALUE 55
print("iii. After remove(55):    ", L)
popped = L.pop()      # removes (and returns) the LAST element by default
print(f"     After pop() (removed {popped}):", L)

# iv. Sorting
L.sort()
print("iv.  Ascending: ", L)
L.sort(reverse=True)
print("     Descending:", L)

# v. Slicing
print("v.   First three:", L[:3])
print("     Last three: ", L[-3:])

# vi. List comprehension - elements greater than the average
avg = sum(L) / len(L)
above_avg = [x for x in L if x > avg]
print(f"vi.  Average of L = {avg:.2f}")
print("     Elements greater than average:", above_avg)


# =====================================================================
# Q2. Tuples
# =====================================================================
print("\n" + "=" * 60)
print("Q2. TUPLES")
print("=" * 60)

# First 8 values of the ORIGINAL list from Q1 (digits x 10, before modifications)
original_L = [d * 10 for d in digits]
scores = tuple(original_L[:8])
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


# =====================================================================
# Q3. Random numbers
# =====================================================================
print("\n" + "=" * 60)
print("Q3. RANDOM NUMBERS")
print("=" * 60)

random.seed(ROLL_NO)

# i. 100 random numbers between 100 and 900 (inclusive)
nums = [random.randint(100, 900) for _ in range(100)]
print("i.   Random list:", nums)

# ii. Odd numbers
odds = [n for n in nums if n % 2 != 0]
print(f"ii.  Odd numbers ({len(odds)}):", odds)

# iii. Even numbers
evens = [n for n in nums if n % 2 == 0]
print(f"iii. Even numbers ({len(evens)}):", evens)


# iv. Prime numbers
def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


primes = [n for n in nums if is_prime(n)]
print(f"iv.  Prime numbers ({len(primes)}):", primes)

# v. Most frequent number
most_common_num, freq = Counter(nums).most_common(1)[0]
print(f"v.   Most frequent number = {most_common_num}, occurs {freq} time(s)")


# =====================================================================
# Q4. Sets
# =====================================================================
print("\n" + "=" * 60)
print("Q4. SETS")
print("=" * 60)

# Using the same digits of the roll number from Q1 (before multiplying by 10).
# Sets automatically drop duplicate values.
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


# =====================================================================
# Q5. Dictionaries
# =====================================================================
print("\n" + "=" * 60)
print("Q5. DICTIONARIES")
print("=" * 60)

my_dict = {
    "name": "Harsh Sonkar",
    "roll_no": "1024170035",
    "branch": "CSE",
    "age": 20,
    "city": "Mumbai",
}
original_dict = dict(my_dict)   # untouched copy for later parts
print("Original:", my_dict)

# i. Rename "city" -> "location" (keeps the key order, works for any dict)
my_dict = {("location" if k == "city" else k): v for k, v in my_dict.items()}
print("i.    Renamed city -> location:", my_dict)

# ii. Add cgpa
my_dict["cgpa"] = 7.2
print("ii.   Added cgpa:", my_dict)

# iii. Increase age by 1
my_dict["age"] += 1
print("iii.  Age + 1:", my_dict)

# iv. Delete "branch" with pop() and with del, on separate copies
copy1 = my_dict.copy()
removed_value = copy1.pop("branch")
print(f"iv.   Using pop() (returned '{removed_value}'):", copy1)

copy2 = my_dict.copy()
del copy2["branch"]
print("      Using del:", copy2)
# pop() removes the key AND returns its value; del just removes it and returns nothing.

# v. Iterate with .items()
print("v.")
for key, value in my_dict.items():
    print(f"      {key} → {value}")

# vi. Safe access of a missing key
if "email" in my_dict:
    print("vi.   Email:", my_dict["email"])
else:
    print("vi.   'email' key not found - no email on record.")

# vii. Merge with a friend's dictionary
friend_dict = {
    "name": "Aarav Mehta",
    "roll_no": "1024170099",
    "branch": "ECE",
    "age": 19,
    "city": "Pune",
}
merged = {**original_dict, **friend_dict}
print("vii.  Merged:", merged)
# When both dicts share a key, the value from the dict unpacked LAST (friend_dict here) wins.

# viii. Only string values
string_only = {k: v for k, v in original_dict.items() if isinstance(v, str)}
print("viii. String values only:", string_only)
