import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

X = pd.read_csv("datasets/encoded_ai_usage.csv")

results = []

for method in ["ward", "average", "complete"]:
    for k in range(2, 11):
        model = AgglomerativeClustering(
            n_clusters=k,
            linkage=method
        )

        labels = model.fit_predict(X)
        score = silhouette_score(X, labels)

        results.append({
            "Linkage": method,
            "Clusters": k,
            "Silhouette": score
        })

        print(f"{method}, K={k}, Score={score:.4f}")

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/hierarchical_evaluation.csv",
    index=False
)

best = results_df.loc[results_df["Silhouette"].idxmax()]

print("\nBest Configuration:")
print(best)

# Generate dendrogram
Z = linkage(X, method=best["Linkage"])

plt.figure(figsize=(12, 6))
dendrogram(Z, truncate_mode="lastp", p=30)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Groups")
plt.ylabel("Distance")
plt.tight_layout()
plt.savefig("results/dendrogram.png")
plt.close()

print("\nHierarchical clustering completed successfully!")
