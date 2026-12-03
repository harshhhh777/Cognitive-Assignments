"""
UCS420: Cognitive Computing - Assignment 2
Q1. Lists
Name: Harsh Sonkar | Roll No: 1024170035 | Branch: CSE
"""

ROLL_NO = 1024170035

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
