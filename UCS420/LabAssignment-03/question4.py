import os

import pandas as pd

path = os.path.join(os.path.dirname(__file__), "iris.csv")
df = pd.read_csv(path)

print(df.head())
