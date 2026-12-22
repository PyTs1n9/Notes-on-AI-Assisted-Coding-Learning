import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

base = Path(__file__).resolve().parent
input_path = base.parent.parent / 'exam' / 'tables' / 'return_batches.csv'

df = pd.read_csv(input_path)
features = ['trays', 'peak_per_min', 'leftover_kg']
X = StandardScaler().fit_transform(df[features])

models = {}
results = []

for k in range(2, 7):
	model = KMeans(n_clusters=k, random_state=42, n_init=10)
	labels = model.fit_predict(X)
	models[k] = model
	results.append([k, model.inertia_, silhouette_score(X, labels)])

metrics = pd.DataFrame(results, columns=["K", "WCSS", "silhouette"])
best_k = int(metrics.loc[metrics['silhouette'].idxmax(), 'K'])
print(metrics)
print("选择 K =", best_k)

df["cluster"] = models[best_k].labels_ + 1
means = df.groupby("cluster")[features].mean()
print(means)

metrics.to_csv("k_metrics.csv", index=False)
df.to_csv("batch_clusters.csv", index=False)
means.to_csv("cluster_means.csv")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(metrics["K"], metrics["WCSS"], "o-")
axes[0].set(xlabel="K", ylabel="WCSS", xticks=range(2, 7))
axes[1].plot(metrics["K"], metrics["silhouette"], "o-")
axes[1].set(xlabel="K", ylabel="Silhouette score", xticks=range(2, 7))
plt.tight_layout()
plt.savefig("k_metrics.png", dpi=150)
plt.show()
