import os

import pandas as pd

path = os.path.join(os.path.dirname(__file__), "iris.csv")
df = pd.read_csv(path)

# delete row 4 and column 3
df = df.drop(index=4)
df = df.drop(columns=df.columns[3])

print(df)
