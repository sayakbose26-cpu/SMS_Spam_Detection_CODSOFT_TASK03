import pandas as pd 
df = pd.read_csv("dataset/spam.csv", encoding="latin1")
print(df.columns.to_list())
X = df.drop(columns=["v1"])
y = df["v1"]
print(X)
print(y)