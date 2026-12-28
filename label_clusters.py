import pandas as pd

df = pd.read_csv("results/clustered_ai_users.csv")

cluster_names = {
    0: "ChatGPT-Oriented Learning Users",
    1: "Multi-Tool and Content-Oriented Users",
    2: "Research-Oriented AI Users"
}

df["Cluster_Name"] = df["Cluster"].map(cluster_names)

df.to_csv(
    "results/final_clustered_users.csv",
    index=False
)

summary = df["Cluster_Name"].value_counts().reset_index()
summary.columns = ["User_Group", "Respondents"]

summary["Percentage"] = (
    summary["Respondents"] / len(df) * 100
).round(2)

summary.to_csv("results/cluster_summary.csv", index=False)

print(summary.to_string(index=False))
print("\nCluster naming completed successfully!")