import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

X = pd.read_csv("datasets/encoded_ai_usage.csv")

results = []

for eps in [1.5, 2.0, 2.5, 3.0, 3.5]:
    for min_samples in [3, 5, 10, 15]:

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        labels = model.fit_predict(X)

        clusters = len(set(labels) - {-1})
        noise = np.sum(labels == -1)
        mask = labels != -1

        score = np.nan

        if 2 <= clusters < mask.sum():
            score = silhouette_score(
                X[mask], labels[mask]
            )

        results.append({
            "Epsilon": eps,
            "Min_Samples": min_samples,
            "Clusters": clusters,
            "Noise_Points": noise,
            "Coverage_Percent": mask.mean() * 100,
            "Silhouette": score
        })

        print(
            f"Eps={eps}, Min={min_samples}, "
            f"Clusters={clusters}, Noise={noise}, "
            f"Score={score:.4f}"
        )

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/dbscan_evaluation.csv",
    index=False
)

valid = results_df.dropna(subset=["Silhouette"])

if not valid.empty:
    print("\nTop DBSCAN Configurations:")
    print(valid.sort_values(
        "Silhouette", ascending=False
    ).head())
else:
    print("\nNo valid multi-cluster configuration found.")

print("\nDBSCAN analysis completed successfully!")