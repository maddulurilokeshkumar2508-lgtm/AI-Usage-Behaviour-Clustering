import pandas as pd

df = pd.read_csv("datasets/ai_usage.csv")

print("Original Shape:", df.shape)

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

# Remove extra spaces from column names
df.columns = df.columns.str.strip()

# Remove extra spaces from text values
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

# Save cleaned dataset
df.to_csv("datasets/cleaned_ai_usage.csv", index=False)

print("Cleaned Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())
print("\nDataset cleaned successfully!")
