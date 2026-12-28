import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

X = pd.read_csv("datasets/encoded_ai_usage.csv")

models = {
    "K-Means": KMeans(
        n_clusters=3, random_state=42, n_init=10
    ),
    "Hierarchical": AgglomerativeClustering(
        n_clusters=2, linkage="average"
    ),
    "DBSCAN High Score": DBSCAN(
        eps=1.5, min_samples=5
    ),
    "DBSCAN High Coverage": DBSCAN(
        eps=2.5, min_samples=3
    )
}

results = []

for name, model in models.items():

    labels = model.fit_predict(X)
    mask = labels != -1

    results.append({
        "Model": name,
        "Clusters": len(set(labels) - {-1}),
        "Silhouette": silhouette_score(
            X[mask], labels[mask]
        ),
        "Davies_Bouldin": davies_bouldin_score(
            X[mask], labels[mask]
        ),
        "Calinski_Harabasz": calinski_harabasz_score(
            X[mask], labels[mask]
        ),
        "Coverage_Percent": mask.mean() * 100,
        "Noise_Points": int((~mask).sum())
    })

    print("\n", name)
    print(pd.Series(labels).value_counts().sort_index())

results_df = pd.DataFrame(results)

print("\nFinal Model Comparison:")
print(results_df.to_string(index=False))

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

for metric in [
    "Silhouette",
    "Davies_Bouldin",
    "Calinski_Harabasz",
    "Coverage_Percent"
]:
    plt.figure(figsize=(10, 5))
    plt.bar(results_df["Model"], results_df[metric])
    plt.title(f"Model Comparison - {metric}")
    plt.ylabel(metric)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"results/comparison_{metric}.png")
    plt.close()

print("\nModel comparison completed successfully!")