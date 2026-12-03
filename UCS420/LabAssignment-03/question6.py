import os

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

folder = os.path.dirname(os.path.abspath(__file__))

data = {
    "Employee_ID": [101, 102, 103, 104, 105],
    "Name": ["Alice", "Bob", "Charlie", "Diana", "Edward"],
    "Department": ["HR", "IT", "IT", "Marketing", "Sales"],
    "Age": [29, 34, 41, 28, 38],
    "Salary": [50000, 70000, 65000, 55000, 60000],
    "Years_of_Experience": [4, 8, 10, 3, 12],
    "Joining_Date": ["2020-03-15", "2017-07-19", "2013-06-01", "2021-02-10", "2010-11-25"],
    "Gender": ["Female", "Male", "Male", "Female", "Male"],
    "Bonus": [5000, 7000, 6000, 4500, 5000],
    "Rating": [4.5, 4.0, 3.8, 4.7, 3.5],
}
pd.DataFrame(data).to_csv(os.path.join(folder, "employees.csv"), index=False)

df = pd.read_csv(os.path.join(folder, "employees.csv"))

print("=== (a) Shape ===")
print(df.shape)

print("\n=== (b) Info ===")
df.info()

print("\n=== (c) Descriptive statistics ===")
print(df.describe())

print("\n=== (d) First 5 rows ===")
print(df.head(5))
print("\n=== (d) Last 3 rows ===")
print(df.tail(3))

print("\n=== (e) Statistics ===")
print(f"  {'Average salary':16}: {df['Salary'].mean()}")
print(f"  {'Total bonus':16}: {df['Bonus'].sum()}")
print(f"  {'Youngest age':16}: {df['Age'].min()}")
print(f"  {'Highest rating':16}: {df['Rating'].max()}")

print("\n=== (f) Sorted by Salary (descending) ===")
print(df.sort_values("Salary", ascending=False))


def category(rating):
    if rating >= 4.5:
        return "Excellent"
    elif rating >= 4.0:
        return "Good"
    return "Average"


print("\n=== (g) Performance category ===")
df["Performance"] = df["Rating"].apply(category)
print(df[["Name", "Rating", "Performance"]])

print("\n=== (h) Missing values ===")
print(df.isnull().sum())

print("\n=== (i) Rename Employee_ID to ID ===")
df = df.rename(columns={"Employee_ID": "ID"})
print(df.columns.tolist())

print("\n=== (j) i. More than 5 years of experience ===")
print(df[df["Years_of_Experience"] > 5])
print("\n=== (j) ii. IT department ===")
print(df[df["Department"] == "IT"])

print("\n=== (k) Tax column (10% of Salary) ===")
df["Tax"] = df["Salary"] * 0.10
print(df[["Name", "Salary", "Tax"]])

print("\n=== (l) Save modified DataFrame ===")
df.to_csv(os.path.join(folder, "employees_modified.csv"), index=False)
print("Saved to employees_modified.csv")
