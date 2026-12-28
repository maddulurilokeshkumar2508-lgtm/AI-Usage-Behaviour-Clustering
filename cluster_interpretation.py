import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("datasets/cleaned_ai_usage.csv")
X = pd.read_csv("datasets/encoded_ai_usage.csv")

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = model.fit_predict(X)

df.to_csv(
    "results/clustered_ai_users.csv",
    index=False
)

profiles = []

for cluster in sorted(df["Cluster"].unique()):

    group = df[df["Cluster"] == cluster]

    print(f"\n{'=' * 50}")
    print(f"CLUSTER {cluster}")
    print("Total Respondents:", len(group))

    for col in df.columns[:-1]:

        counts = group[col].value_counts()
        top_value = counts.index[0]
        percentage = counts.iloc[0] / len(group) * 100

        overall = (df[col] == top_value).mean() * 100

        print(f"\n{col}")
        print(f"{top_value}: {percentage:.2f}%")
        print(f"Overall: {overall:.2f}%")

        profiles.append({
            "Cluster": cluster,
            "Feature": col,
            "Dominant_Response": top_value,
            "Cluster_Percentage": percentage,
            "Overall_Percentage": overall,
            "Difference": percentage - overall
        })

pd.DataFrame(profiles).to_csv(
    "results/cluster_profiles.csv",
    index=False
)

df["Cluster"].value_counts().sort_index().plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("AI User Cluster Distribution")
plt.xlabel("Cluster")
plt.ylabel("Number of Respondents")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("results/cluster_distribution.png")
plt.close()

print("\nCluster interpretation completed successfully!")