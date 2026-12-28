import pandas as pd

df = pd.read_csv("datasets/ai_usage.csv")

print("Dataset Shape:", df.shape)
print("\nColumn Names:", df.columns.tolist())
print("\nFirst 5 Rows:", df.head())
print("\nMissing Values:", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nUnique Values:", df.nunique())