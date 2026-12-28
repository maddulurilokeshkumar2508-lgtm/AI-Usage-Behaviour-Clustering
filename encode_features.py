import pandas as pd

df = pd.read_csv("datasets/cleaned_ai_usage.csv")

# Convert categorical features into binary numbers
encoded_df = pd.get_dummies(df, dtype=int)

# Save encoded dataset
encoded_df.to_csv("datasets/encoded_ai_usage.csv", index=False)

print("Original Shape:", df.shape)
print("Encoded Shape:", encoded_df.shape)

print("\nEncoded Data:")
print(encoded_df.head())

print("\nFeature encoding completed successfully!")