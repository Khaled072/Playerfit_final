import joblib
import numpy as np
import pandas as pd


# -----------------------------
# 1. Load trained K-Means model
# -----------------------------

model_data = joblib.load(
    "models/kmeans_model.joblib"
)

final_model = model_data["model"]

df = model_data["df"]

X_scaled = model_data["X_scaled"]

feature_columns = model_data["feature_columns"]

imputer = model_data["imputer"]

scaler = model_data["scaler"]

#to call in app
def get_kmeans_recommendations(player_name):

    # Find the selected player
    matches = df[
        df["Player"].str.strip().str.casefold()
        == player_name.strip().casefold()
    ].copy()

    if matches.empty:
        raise ValueError(
            f"Player not found: {player_name}"
        )

    # If the player appears for multiple squads,
    # use the record with the most minutes.
    target_player = matches.loc[
        matches["Min"].idxmax()
    ]

    target_index = target_player.name

    target_vector = X_scaled[target_index]

    target_cluster = target_player["Cluster"]


    # -----------------------------
    # Find candidates in the same K-Means cluster
    # -----------------------------

    candidate_mask = (
        (df["Cluster"] == target_cluster)
        & (df["Player"] != target_player["Player"])
    )

    candidates = df[candidate_mask].copy()


    # -----------------------------
    # Calculate Euclidean distance
    # -----------------------------

    candidate_indices = candidates.index.tolist()

    candidate_vectors = X_scaled[
        candidate_indices
    ]

    distances = np.linalg.norm(
        candidate_vectors - target_vector,
        axis=1
    )

    candidates["Distance"] = distances

    # Avoid showing the same player more than once
    candidates = candidates.drop_duplicates(
        subset=["Player"]
    )

    # Smaller distance means greater similarity
    top_three = candidates.sort_values(
        by="Distance",
        ascending=True
    ).head(3)

    return target_player, top_three


if __name__ == "__main__":
    # -----------------------------
    # 5. Ask for the player
    # -----------------------------

    target_name = input("Enter the player name: ").strip()

    matches = df[
        df["Player"].str.lower() == target_name.lower()
    ].copy()

    if matches.empty:
        print(f"\nPlayer not found: {target_name}")
        print("\nTry one of these names:")
        print(df["Player"].head(20).to_string(index=False))
        exit()


    # If the player appears for multiple squads,
    # use the record with the most minutes.
    target_row = matches.loc[matches["Min"].idxmax()]

    target_index = target_row.name
    target_vector = X_scaled[target_index]

    target_position = str(target_row["Pos"])
    target_cluster = target_row["Cluster"]


    # -----------------------------
    # 6. Find candidates in the same K-Means cluster
    # -----------------------------

    # Suppose the selected player belongs to Cluster 2.

    # Step 6 says:
    # Only consider players who are also in Cluster 2.
    # Keep players from the same cluster.
    # Position is not used as a strict filter because
    # players from different positions may have similar roles.
    candidate_mask = (
        (df["Cluster"] == target_cluster)
        & (df["Player"] != target_row["Player"])
    )

    candidates = df[candidate_mask].copy()



    # -----------------------------
    # 7. Calculate Euclidean distance

    # This compares the selected player against every one of those candidates in the same cluster.

    # It calculates how far each candidate is from the target player statistically.
    # -----------------------------

    candidate_indices = candidates.index.tolist()

    candidate_vectors = X_scaled[candidate_indices]

    distances = np.linalg.norm(
        candidate_vectors - target_vector,
        axis=1
    )

    candidates["Distance"] = distances

    # Avoid showing the same player more than once
    candidates = candidates.drop_duplicates(
        subset=["Player"]
    )

    # Smaller distance means greater similarity
    top_three = candidates.sort_values(
        by="Distance",
        ascending=True
    ).head(3)



    # Step 6:
    # Which players are allowed to compete?

    # Step 7:
    # Which of those players are the closest matches?

    #EXAMPLE:

    # Target player: Player X
    # Target cluster: Cluster 2

    # Step 6:
    # Keep Players A, B, C, D, and E because they are also in Cluster 2.

    # Step 7:
    # Compare their statistics to Player X.

    # Player C: distance 0.8
    # Player A: distance 1.2
    # Player E: distance 1.5
    # Player B: distance 2.7
    # Player D: distance 3.1

    # Recommendations:
    # 1. Player C
    # 2. Player A
    # 3. Player E


    #EXAMPLE END


    # -----------------------------
    # 8. Display recommendations
    # -----------------------------

    print("\nInput player:")
    print(f"Name: {target_row['Player']}")
    print(f"Position: {target_position}")
    print(f"Squad: {target_row['Squad']}")
    print(f"Cluster: {target_cluster}")

    print("\nTop 3 replacement options:")

    print(
        top_three[
            [
                "Player",
                "Pos",
                "Squad",
                "Comp",
                "Age",
                "Distance",
                "Cluster",
            ]
        ].to_string(
            index=False,
            formatters={
                "Distance": "{:.2f}".format
            }
        )
    )