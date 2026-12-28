import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("datasets/cleaned_ai_usage.csv")

os.makedirs("results", exist_ok=True)

for i, col in enumerate(df.columns, start=1):
    print("\n", col)
    print(df[col].value_counts())

    plt.figure(figsize=(12, 6))
    df[col].value_counts().plot(kind="barh")
    plt.title(col, fontsize=11)
    plt.xlabel("Number of Responses")
    plt.ylabel("Categories")
    plt.tight_layout()
    plt.savefig(f"results/feature_{i}.png", dpi=150)
    plt.close()

print("\nEDA completed successfully!")
print("8 graphs saved in results folder.")