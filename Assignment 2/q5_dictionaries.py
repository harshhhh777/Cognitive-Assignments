"""
UCS420: Cognitive Computing - Assignment 2
Q5. Dictionaries
Name: Harsh Sonkar | Roll No: 1024170035 | Branch: CSE
"""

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
