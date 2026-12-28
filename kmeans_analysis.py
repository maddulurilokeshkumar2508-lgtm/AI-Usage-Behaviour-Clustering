import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X = pd.read_csv("datasets/encoded_ai_usage.csv")

inertias = []
scores = []
k_values = range(2, 11)

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X)

    inertias.append(model.inertia_)
    score = silhouette_score(X, labels)
    scores.append(score)

    print(f"K={k}, Inertia={model.inertia_:.2f}, Silhouette={score:.4f}")

# Elbow Method graph
plt.figure(figsize=(8, 5))
plt.plot(k_values, inertias, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.grid()
plt.savefig("results/elbow_method.png")
plt.close()

# Silhouette Score graph
plt.figure(figsize=(8, 5))
plt.plot(k_values, scores, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Analysis")
plt.grid()
plt.savefig("results/silhouette_analysis.png")
plt.close()

# Save evaluation results
results = pd.DataFrame({
    "Clusters": list(k_values),
    "Inertia": inertias,
    "Silhouette": scores
})

results.to_csv("results/kmeans_evaluation.csv", index=False)

best_k = list(k_values)[scores.index(max(scores))]

print("\nBest K by Silhouette Score:", best_k)
print("Best Silhouette Score:", round(max(scores), 4))
print("K-Means analysis completed successfully!")