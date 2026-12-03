import pandas as pd

data = {
    "Tid": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Refund": ["Yes", "No", "No", "Yes", "No", "No", "Yes", "No", "No", "No"],
    "Marital Status": ["Single", "Married", "Single", "Married", "Divorced",
                       "Married", "Divorced", "Single", "Married", "Single"],
    "Taxable Income": ["125K", "100K", "70K", "120K", "95K", "60K", "220K", "85K", "75K", "90K"],
    "Cheat": ["No", "No", "No", "No", "Yes", "No", "No", "Yes", "No", "Yes"],
}
df = pd.DataFrame(data)

print("=== 1. Rows from index 3 to 7 ===")
print(df.iloc[3:7])

print("\n=== 2. Rows 4 to 8, columns 2 to 4 ===")
print(df.iloc[4:8, 2:4])

print("\n=== 3. All rows, columns 1 to 3 (including 3) ===")
print(df.iloc[:, 1:4])
