import os
import joblib

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn import cluster
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    silhouette_samples
)

from sklearn.decomposition import PCA


INPUT_FILE = "data/players_combined_corrected.csv"


# -----------------------------
# 1. Load and prepare data
# -----------------------------

df = pd.read_csv(INPUT_FILE)

# Remove goalkeepers
df = df[~df["Pos"].str.contains("GK", na=False)].copy()

# Remove players with too little playing time
df = df[df["Min"] >= 450].copy()

# Statistics to convert into per-90 values
per_90_columns = [
    "Gls",
    "Ast",
    "G+A-PK",
    "xG",
    "xAG",
    "Sh",
    "SoT",
    "PrgC",
    "PrgP",
    "PrgR",
    "KP",
    "PPA",
    "SCA",
    "GCA",
    "Tkl",
    "TklW",
    "Int",
    "Clr",
    "Carries",
    "CPA",
    "Rec",
]

for column in per_90_columns:
    if column in df.columns:
        df[f"{column}_per90"] = (
            df[column] / df["90s"].replace(0, np.nan)
        )


# -----------------------------
# 2. Select model features
# -----------------------------

feature_columns = [
    "Age",

    # Attacking
    "Gls_per90",
    "Ast_per90",
    "G+A-PK_per90",
    "xG_per90",
    "xAG_per90",
    "Sh_per90",
    "SoT_per90",

    # Passing and progression
    "PrgC_per90",
    "PrgP_per90",
    "PrgR_per90",
    "KP_per90",
    "PPA_per90",
    "Cmp%",

    # Chance creation
    "SCA_per90",
    "GCA_per90",

    # Defending
    "Tkl_per90",
    "TklW_per90",
    "Int_per90",
    "Clr_per90",

    # Possession
    "Carries_per90",
    "CPA_per90",
    "Rec_per90",

    # Efficiency
    "SoT%",
    "G/Sh",
    "G/SoT",
    "Tkl%",
    "Succ%",
    "Won%",
]

# Keep only features that exist
feature_columns = [
    column for column in feature_columns
    if column in df.columns
]

X = df[feature_columns].copy()

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing values
imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)


# -----------------------------
# 3. Test different cluster sizes
# -----------------------------


#This creates an empty dictionary to store the silhouette score for each possible number of clusters.

#A silhouette score measures how well-separated your clusters are.

# For each player, it asks:
# 1. How similar is this player to others in their own cluster?
# 2. How different is this player from players in the nearest other cluster?
# The score ranges from -1 to 1:
# - Close to 1: excellent clustering; the player fits strongly into their cluster.
# - Around 0: clusters overlap; the player could reasonably belong to multiple clusters.
# - Below 0: the player may be assigned to the wrong cluster.
# A general interpretation is:

# 0.70–1.00	Very strong separation
# 0.50–0.69	Good separation
# 0.25–0.49	Reasonable or moderate
# 0.00–0.24	Weak separation
# Below 0	Poor clustering

silhouette_results = {}
# Inertia measures how close players are to the center of their assigned cluster.

# Lower inertia means the players are closer to their cluster centers.
inertia_results = {}

#This tests cluster sizes from 4 through 10.
for k in range(4, 11):
    model = KMeans(
        n_clusters=k,
        random_state=42, #random_state=42 K-Means initially places its cluster centers somewhat randomly. #Setting random_state=42 ensures that the initial placement is consistent across runs, making your results reproducible.
        n_init=20 #Number of times the k-means algorithm will be run with different centroid seeds.
    )

    cluster_labels = model.fit_predict(X_scaled) #This line trains K-Means using the scaled data. It then assigns every player a cluster label.

    # Player A → Cluster 0
    # Player B → Cluster 2
    # Player C → Cluster 1

    #Calculating the silhouette score
    #the function: s(i) = (b(i) - a(i)) / max(a(i), b(i))
    score = silhouette_score(
        X_scaled,
        cluster_labels
    )

    # Lower inertia is better,
    # but inertia naturally decreases as k increases
    # This retrieves the inertia calculated by K-Means.

    # Inertia measures the total squared distance between each player and the center of their assigned cluster.
    inertia = model.inertia_

    silhouette_results[k] = score
    inertia_results[k] = inertia

    print(
        f"Clusters: {k} | "
        f"Silhouette score: {score:.4f}"
        f" | Inertia: {inertia:.2f}"
    )

#This section is for graphs
# -----------------------------
# 3A. Plot K-Means evaluation metrics
# -----------------------------

os.makedirs("results", exist_ok=True)

k_values = list(silhouette_results.keys())
silhouette_values = list(silhouette_results.values())
inertia_values = list(inertia_results.values())

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

# Silhouette score plot
axes[0].plot(
    k_values,
    silhouette_values,
    marker="o"
)

axes[0].set_title("Silhouette Score by Number of Clusters")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Silhouette Score")
axes[0].set_xticks(k_values)
axes[0].grid(True)

# Mark the best silhouette score
best_k_for_plot = max(
    silhouette_results,
    key=silhouette_results.get
)

axes[0].scatter(
    best_k_for_plot,
    silhouette_results[best_k_for_plot],
    color="red",
    s=100,
    label=f"Best k = {best_k_for_plot}"
)

axes[0].legend()


# Inertia/elbow plot
axes[1].plot(
    k_values,
    inertia_values,
    marker="o"
)

axes[1].set_title("Elbow Plot")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Inertia")
axes[1].set_xticks(k_values)
axes[1].grid(True)


plt.tight_layout()

plt.savefig(
    "results/kmeans_evaluation_plots.png",
    dpi=300
)

plt.show()
#graph section end

# -----------------------------
# 4. Choose the best cluster size
# -----------------------------

#The best number of clusters is the one that maximizes the silhouette score. This means that players within each cluster are as similar as possible, while players in different clusters are as distinct as possible.
best_k = max(

    silhouette_results,
    key=silhouette_results.get
)

print("\nBest number of clusters:", best_k)
print(
    "Best silhouette score:",
    round(silhouette_results[best_k], 4)
)


# -----------------------------
# 5. Train the final K-Means model
# -----------------------------


final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=20
)

df["Cluster"] = final_model.fit_predict(X_scaled)
final_labels = df["Cluster"].to_numpy()


#more testing

# -----------------------------
# 5C. Test K-Means stability
#ARI close to 1 → clusters are very stable
# ARI close to 0 → clusters change significantly between runs

#We are testing whether your K-Means clusters are stable and repeatable.

# K-Means begins with randomly chosen cluster centers. Different starting points could potentially produce different clusters.

# Example
# If the model produces almost the same groups every time:
# Average ARI: 0.98

# That means the model is highly stable.

# If the model produces very different groups:
# Average ARI: 0.35

# That means the clustering may depend heavily on the random initialization.

# The test is not measuring accuracy, because we do not have correct cluster labels.

# -----------------------------

reference_labels = df["Cluster"].to_numpy()


#more testing
# -----------------------------
# 5D. Visualize clusters with PCA

# The PCA graph is testing whether your K-Means clusters appear visually separated.

# Your model uses many features, so it is impossible to graph all dimensions at once. PCA compresses those features into two new dimensions:
# Many statistical features
#         ↓
# Principal Component 1
# Principal Component 2

# Then the graph colors each player according to their K-Means cluster.
# What to look for
# If the colors form separate groups:
# Cluster 0 ●●●        Cluster 1 ▲▲▲

# that supports the idea that the clusters are separated.

# If the colors overlap heavily:
# ●▲●▲●▲●▲

# that supports the low silhouette score and suggests the clusters are not clearly distinct.
# Important limitation
# PCA is mainly a visualization tool, not an accuracy test.

# It shows only two dimensions of your full dataset. Clusters might overlap in the graph but still be separated in the original higher-dimensional data—or appear separated in the graph while overlapping elsewhere.
# -----------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

explained_variance = (
    pca.explained_variance_ratio_.sum() * 100
)

plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=final_labels,
    cmap="viridis",
    alpha=0.7
)

plt.title(
    "K-Means Clusters Visualized with PCA"
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.text(
    0.02,
    0.02,
    f"Variance shown: {explained_variance:.1f}%",
    transform=plt.gca().transAxes
)

plt.tight_layout()

plt.savefig(
    "results/kmeans_pca_clusters.png",
    dpi=300
)

plt.show()
#testing end

stability_scores = []

for seed in range(10):

    test_model = KMeans(
        n_clusters=best_k,
        random_state=seed,
        n_init=20
    )

    test_labels = test_model.fit_predict(X_scaled)

    score = adjusted_rand_score(
        reference_labels,
        test_labels
    )

    stability_scores.append(score)

print("\nK-Means stability:")
print(f"Average ARI: {np.mean(stability_scores):.4f}")
print(f"Minimum ARI: {np.min(stability_scores):.4f}")
print(f"Maximum ARI: {np.max(stability_scores):.4f}")
#end of more testing



#print values to assess
# -----------------------------
# 5A. Evaluate final K-Means model
# -----------------------------

final_labels = df["Cluster"].to_numpy()

final_silhouette = silhouette_score(
    X_scaled,
    final_labels
)

print("\nFinal K-Means evaluation:")
print(f"Silhouette score: {final_silhouette:.4f}")
print(f"Inertia: {final_model.inertia_:.2f}")


#end print values to assess

#testing
# -----------------------------
# 5A.1 Individual silhouette scores
# We are testing how well **each individual player fits inside their assigned cluster**.

# The regular silhouette score gives only one average number:

# ```text
# Overall score = 0.2518
# ```

# But that average could hide different situations:

# ```text
# Some players fit very well
# Some players are uncertain
# Some players may belong in another cluster
# ```

# `silhouette_samples()` calculates one score for every player.

# For each player, it asks:

# 1. How close is this player to other players in their own cluster?
# 2. How far is this player from the nearest other cluster?

# ### Individual score meanings

# ```text
# Positive score → player fits reasonably well in their cluster
# Score near 0   → player lies between clusters
# Negative score → player may fit better in another cluster
# ```

# For example:

# ```text
# Player A:  0.72  → strong fit
# Player B:  0.08  → uncertain fit
# Player C: -0.21  → possibly assigned to the wrong cluster
# ```

# The code then reports:

# ```text
# Average score   → overall clustering quality
# Minimum score   → worst-fitting player
# Maximum score   → best-fitting player
# Negative count  → number of questionable assignments
# ```

# So this test checks whether your overall score of `0.2518` represents all players fairly, or whether it is hiding many players that do not fit their assigned clusters.
# -----------------------------

individual_scores = silhouette_samples(
    X_scaled,
    final_labels
)

print("\nIndividual silhouette scores:")
print(f"Average: {individual_scores.mean():.4f}")
print(f"Minimum: {individual_scores.min():.4f}")
print(f"Maximum: {individual_scores.max():.4f}")

negative_scores = (
    individual_scores < 0
).sum()

print(
    f"Players with negative scores: "
    f"{negative_scores}"
)
#testing end

#more evaluation metrics
# -----------------------------
# 5B. Compare inertia with baseline
# -----------------------------

# Baseline: all players treated as one cluster
baseline_model = KMeans(
    n_clusters=1,
    random_state=42,
    n_init=20
)

baseline_model.fit(X_scaled)

baseline_inertia = baseline_model.inertia_
final_inertia = final_model.inertia_

# Percentage reduction in within-cluster variation
inertia_reduction = (
    1 - (final_inertia / baseline_inertia)
) * 100

# Average squared distance per player
average_inertia_per_player = (
    final_inertia / X_scaled.shape[0]
)

print("\nK-Means performance assessment:")
print(f"Final inertia: {final_inertia:.2f}")
print(f"Baseline inertia: {baseline_inertia:.2f}")
print(f"Inertia reduction: {inertia_reduction:.2f}%")
print(
    "Average squared distance per player:",
    round(average_inertia_per_player, 4)
)
#end of more evaluation metrics



#graphs
# #One-cluster baseline
#         versus
# Your final K-Means model
#That visually demonstrates that K-Means reduced the total within-cluster variation compared with treating every player as one large group.
# -----------------------------
# 5B.1 Plot baseline comparison
# -----------------------------

labels = [
    "One-cluster baseline",
    f"Final K-Means (k={best_k})"
]

inertia_values = [
    baseline_inertia,
    final_inertia
]

plt.figure(figsize=(9, 6))

bars = plt.bar(
    labels,
    inertia_values,
    color=["gray", "steelblue"]
)

plt.title("Baseline vs. Final K-Means Inertia")
plt.ylabel("Inertia")
plt.grid(
    axis="y",
    alpha=0.3
)

# Display values above the bars
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    "results/kmeans_baseline_comparison.png",
    dpi=300
)

plt.show()
#end of graphs

# -----------------------------
# 6. Display cluster sizes
# -----------------------------

print("\nPlayers in each cluster:")
print(df["Cluster"].value_counts().sort_index())


# -----------------------------
# 7. Save the clustered dataset
# -----------------------------

os.makedirs("results", exist_ok=True)

output_file = "results/kmeans_clustered_players.csv"

df.to_csv(output_file, index=False)

print(f"\nClustered dataset saved to: {output_file}")

#df["Cluster"] = final_model.fit_predict(X_scaled)

print("\nPosition distribution inside each cluster:")

cluster_positions = pd.crosstab(
    df["Cluster"],
    df["Pos"]
)

print(cluster_positions)

print("\nAverage statistics for each cluster:")

cluster_summary = df.groupby("Cluster")[feature_columns].mean()

print(cluster_summary.round(2))

print("\nPosition percentages inside each cluster:")

position_percentages = pd.crosstab(
    df["Cluster"],
    df["Pos"],
    normalize="index"
) * 100

print(position_percentages.round(1))

# -----------------------------
# 8. Save trained K-Means model
# -----------------------------

os.makedirs("models", exist_ok=True)

model_data = {
    "model": final_model,
    "df": df,
    "X_scaled": X_scaled,
    "feature_columns": feature_columns,
    "imputer": imputer,
    "scaler": scaler,
}

joblib.dump(
    model_data,
    "models/kmeans_model.joblib"
)

print("\nK-Means model saved.")
