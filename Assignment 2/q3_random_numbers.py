"""
UCS420: Cognitive Computing - Assignment 2
Q3. Random numbers
Name: Harsh Sonkar | Roll No: 1024170035 | Branch: CSE
"""

import random
from collections import Counter

ROLL_NO = 1024170035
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
