import os
import pandas as pd
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plot
from sklearn.neighbors import NearestNeighbors

# Load and prepare the same corrected dataset used by the other models
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

currentDirectory = os.getcwd()
plotsFolder = os.path.join(currentDirectory, "results")
os.makedirs(plotsFolder, exist_ok=True)

INPUT_FILE = "data/players_combined_corrected.csv"

df = pd.read_csv(INPUT_FILE)

# Remove goalkeepers
df = df[~df["Pos"].str.contains("GK", na=False)].copy()

# Remove players with too little playing time
df = df[df["Min"] >= 900].copy()

# Statistics to convert into per-90 values
per_90_columns = [
    "Gls",
    "Ast",
    "G+A-PK",
    "xG",
    "xAG",
    "Sh",
    "SoT",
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
        df[f"{column}_per90"] = df[column] / df["90s"].replace(0, np.nan)

# Use the same model features as K-Means/GMM
feature_columns = [
    "Gls_per90",
    "Ast_per90",
    "G+A-PK_per90",
    "xG_per90",
    "xAG_per90",
    "Sh_per90",
    "SoT_per90",


    "PrgP_per90",
    "PrgR_per90",
    "KP_per90",
    "PPA_per90",
    "Cmp%",

    "SCA_per90",
    "GCA_per90",

    "Tkl_per90",
    "TklW_per90",
    "Int_per90",
    "Clr_per90",

    "Carries_per90",
    "CPA_per90",
    "Rec_per90",

    "SoT%",
    "G/Sh",
    "G/SoT",
    "Tkl%",
    "Succ%",
    "Won%",
]

feature_columns = [column for column in feature_columns if column in df.columns]

X_features = df[feature_columns].copy()
X_features = X_features.replace([np.inf, -np.inf], np.nan)

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X_features)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Keep the names expected by the existing KNN functions.
# Reset indices so every player row stays aligned with X_scaled.
player_info_df = df.reset_index(drop=True)
outfield_features_df = pd.DataFrame(X_scaled, columns=feature_columns)

def KNN_Brute_Force():
    # Convert standardized features to a numerical matrix
    X = outfield_features_df.to_numpy()

    # Select a player and set the hyperparameter K
    selected_player = "Virgil van Dijk"
    K = 5

    # Find the matching player record and retrieve its feature vector
    matching_players_df = player_info_df.loc[player_info_df["Player"] == selected_player]       # Returns the row of that player

    if len(matching_players_df) != 1:
        raise ValueError("Expected exactly one matching player: " + selected_player)

    selected_index = matching_players_df.index[0]       # The index of the selected player in the dataset

    query_vector = X[selected_index]                # Feature vector (including all feature values for the selected player (16 feature))

    # Calculate the Euclidean distance to every other player
    neighbors = []

    for candidate_index in range(len(player_info_df)):
        if candidate_index == selected_index:           # Skip the query (selected) player
            continue

        candidate_vector = X[candidate_index]           # Feature vector (including all feature values for the selected player (16 feature))

        euclidean_distance = np.linalg.norm(query_vector - candidate_vector)     # Calculates the Euclidean distance between the selected and candidate players

        candidate_name = player_info_df.iloc[candidate_index]["Player"]     # Find the candidate name only in the database player information
        neighbors.append((candidate_name, euclidean_distance))          # Append a tuple of candidate name and their cosine score to the recommendations list

    # Turn the neighbors list into a DataFrame
    neighbors_df = pd.DataFrame(neighbors, columns=["Player", "EuclideanDistance"])

    # Sort scores by Euclidean distance score from lowest to highest and display the top K neighbors
    top_neighbors_df = neighbors_df.sort_values("EuclideanDistance", ascending=True).head(K)

    print(f"Top {K} nearest players to {selected_player} (Euclidean Distance):")
    print(top_neighbors_df.round(4).to_string(index=False))


def KNN_Scikit_Learn():
    # Convert standardized features to a numerical matrix
    X = outfield_features_df.to_numpy()

    # Select a player and set the hyperparameter K
    selected_player = "Virgil van Dijk"
    K = 5

    # Find the matching player record and retrieve its feature vector
    matching_players_df = player_info_df.loc[player_info_df["Player"] == selected_player]       # Returns the row of that player

    if len(matching_players_df) != 1:
        raise ValueError("Expected exactly one matching player: " + selected_player)

    selected_index = matching_players_df.index[0]       # The index of the selected player in the dataset

    # Request K+1 because the selected player is also stored in X
    knn_model = NearestNeighbors(
        n_neighbors=K + 1,
        metric="euclidean",
        algorithm="kd_tree"
    )

    # Store the player features vectors (data) in memory so they can quickly search for distances later
    knn_model.fit(X)

    # Find the nearest neighbors to the selected player and store their distances and indices in the corresponding arrays 
    distances, indices = knn_model.kneighbors(X[[selected_index]])      # Double brackets preserve the 2D shape (Ex: (1, 16) or [[]])
    # 2D Distance array of size = (1, K), 2D indices array of size = (1, K)

    # Convert neighbor row indices into player names
    sklearn_neighbors = []

    for i in range(len(indices[0])):

        candidate_index = indices[0][i]
        distance = distances[0][i]

        if candidate_index == selected_index:
            continue

        candidate_name = player_info_df.iloc[candidate_index]["Player"]

        sklearn_neighbors.append((candidate_name, distance))

    # Display the the top K neighbors and compare with our manual implementation
    sklearn_neighbors_df = pd.DataFrame(sklearn_neighbors, columns=["Player", "EuclideanDistance"])

    print(f"Top {K} nearest players to {selected_player} (scikit-learn):")
    print(sklearn_neighbors_df.round(4).to_string(index=False))



def K_Nearest_Neighbors_Input():
    # Convert standardized features to a numerical matrix
    X = outfield_features_df.to_numpy()

    # Get and store the a player from the user in selected_player
    selected_player = input("Enter a player name:").strip()

    # Find the matching player record and retrieve its feature vector
    matching_players_df = player_info_df.loc[player_info_df["Player"].str.casefold() == selected_player.casefold()]  # Returns the row of that player

    # Handle incorrect input
    if len(matching_players_df) == 0:
        raise ValueError("Error! Player not found: " + selected_player)

    if len(matching_players_df) > 1:
        raise ValueError("Error! More than one player has that name: " + selected_player)

    selected_index = matching_players_df.index[0]               # The index of the selected player in the dataset
    selected_player = matching_players_df.iloc[0]["Player"]     # Get the actual selected name as displayed in the dataset

    # Get and set the hyperparameter K
    input_K = input("Enter the number of similar players (K): ").strip()

    # Handle incorrect input
    if not input_K.isdigit():
        raise ValueError("Error! K must be a positive whole number.")

    K = int(input_K)

    # Handle incorrect input
    if K < 1 or K >= len(player_info_df):
        raise ValueError(f"K must be between 1 and {len(player_info_df) - 1}.")

    # Request K+1 because the selected player is also stored in X
    knn_model = NearestNeighbors(
        n_neighbors=K + 1,
        metric="euclidean",
        algorithm="brute"
    )

    # Store the player features vectors (data) in memory so they can quickly search for distances later
    knn_model.fit(X)

    # Find the nearest neighbors to the selected player and store their distances and indices in the corresponding arrays 
    distances, indices = knn_model.kneighbors(X[[selected_index]])      # Double brackets preserve the 2D shape (Ex: (1, 16) or [[]])
    # 2D Distance array of size = (1, K + 1), 2D indices array of size = (1, K + 1)

    # Convert neighbor row indices into player names
    sklearn_neighbors = []

    for i in range(len(indices[0])):

        candidate_index = indices[0][i]
        distance = distances[0][i]

        if candidate_index == selected_index:
            continue

        candidate_name = player_info_df.iloc[candidate_index]["Player"]

        sklearn_neighbors.append((candidate_name, distance))

    # Display the the top K neighbors and compare with our manual implementation
    sklearn_neighbors_df = pd.DataFrame(sklearn_neighbors, columns=["Player", "EuclideanDistance"])

    print(f"Top {K} nearest players to {selected_player} (scikit-learn):")
    print(sklearn_neighbors_df.round(4).to_string(index=False))



def K_Nearest_Neighbors_Position():
    # Convert standardized features to a numerical matrix
    X = outfield_features_df.to_numpy()

    # Get and store the a player from the user in selected_player
    selected_player = input("Enter a player name:").strip()

    # Find the matching player record and retrieve its feature vector
    matching_players_df = player_info_df.loc[player_info_df["Player"].str.casefold() == selected_player.casefold()]  # Returns the row of that player

    # Handle incorrect input
    if len(matching_players_df) == 0:
        raise ValueError("Error! Player not found: " + selected_player)

    if len(matching_players_df) > 1:
        raise ValueError("Error! More than one player has that name: " + selected_player)

    selected_index = matching_players_df.index[0]               # The index of the selected player in the dataset
    selected_player = matching_players_df.iloc[0]["Player"]     # Get the actual selected name as displayed in the dataset

    # Get and set the hyperparameter K
    input_K = input("Enter the number of similar players (K): ").strip()

    # Handle incorrect input
    if not input_K.isdigit():
        raise ValueError("Error! K must be a positive whole number.")

    K = int(input_K)

    # Handle incorrect input
    if K < 1 or K >= len(player_info_df):
        raise ValueError(f"K must be between 1 and {len(player_info_df) - 1}.")

    position_filter = input("Filter position (ANY, DF, MF, FW): ").strip().upper()

    if position_filter not in ["ANY", "DF", "MF", "FW"]:
        raise ValueError("Error! Position must be one of the following: ANY, DF, MF, FW.")

    if position_filter == "ANY":
        candidate_rows_df = player_info_df.copy()       # If the user enters any position use the entire data set
    else:
        candidate_rows_df = player_info_df.loc[player_info_df["Pos"].str.contains(position_filter, regex=False)]    # otherwise use only players of that position

    candidate_indices = candidate_rows_df.index.to_numpy()

    # Determine whether the selected player belongs to the eligible candidate players of that position
    eligible_selected_player = selected_index in candidate_indices

    # Count all eligible other players
    avaiable_players = len(candidate_indices) - int(eligible_selected_player)

    if K > avaiable_players:
        raise ValueError(f"Error! Only {avaiable_players} available player in position {position_filter}... Choose a smaller K.")

    # Fix KNN with only the eligible candidates
    candidate_X = X[candidate_indices]

    # Update K where we only request K + 1 if the selected player is in the candidate pool
    K_req = K + int(eligible_selected_player)

    # Request K+1 because the selected player is also stored in X
    knn_model = NearestNeighbors(
        n_neighbors=K_req,
        metric="euclidean",
        algorithm="brute"
    )

    # Store the player features vectors (data) in memory so they can quickly search for distances later
    knn_model.fit(candidate_X)

    # Find the nearest neighbors to the selected player and store their distances and indices in the corresponding arrays 
    distances, indices = knn_model.kneighbors(X[[selected_index]])      # Double brackets preserve the 2D shape (Ex: (1, 16) or [[]])
    # 2D Distance array of size = (1, K_req), 2D indices array of size = (1, K_req)

    # Convert neighbor row indices into player names
    sklearn_neighbors = []

    for i in range(len(indices[0])):
        filtered_index = indices[0][i]
        candidate_index = candidate_indices[filtered_index]
        distance = distances[0][i]

        if candidate_index == selected_index:
            continue

        candidate_name = player_info_df.iloc[candidate_index]["Player"]

        sklearn_neighbors.append((candidate_name, distance))

    # Display the the top K neighbors and compare with our manual implementation
    sklearn_neighbors_df = pd.DataFrame(sklearn_neighbors, columns=["Player", "EuclideanDistance"])

    print(f"Top {K} nearest {position_filter} players to {selected_player} (scikit-learn):")
    print(sklearn_neighbors_df.round(4).to_string(index=False))


def K_Nearest_Neighbors_Custom():
    feature_groups = {
        "Defending": [
            "Tkl_per90",
            "TklW_per90",
            "Int_per90",
            "Clr_per90",
            "Tkl%",
            "Won%",
        ],
        "Attacking": [
            "Gls_per90",
            "G+A-PK_per90",
            "xG_per90",
            "Sh_per90",
            "SoT_per90",
            "SoT%",
            "G/Sh",
            "G/SoT",
        ],
        "Passing": [
            "Ast_per90",
            "xAG_per90",
            "PrgP_per90",
            "KP_per90",
            "PPA_per90",
            "Cmp%",
            "SCA_per90",
            "GCA_per90",
        ],
        "Possession": [
            "PrgC_per90",
            "PrgR_per90",
            "Carries_per90",
            "CPA_per90",
            "Rec_per90",
            "Succ%",
        ],
    }

    # Only use category features that are actually available in this dataset.
    feature_groups = {
        category: [column for column in columns if column in outfield_features_df.columns]
        for category, columns in feature_groups.items()
    }

    feature_percentiles_df = outfield_features_df.rank(pct=True) * 100

    # Create a DataFrame to store the four category scores
    style_scores_df = pd.DataFrame(index=outfield_features_df.index)        # (1457 × 4) matrix

    # Calculate the average percentile rank for each category.
    for category, feature_columns in feature_groups.items():
        style_scores_df[category] = (feature_percentiles_df[feature_columns].mean(axis=1))

    # Ask the user to enter their desired playing style
    requested_scores = []

    for category in feature_groups:
        value_text = input(f"{category} (0-100): ").strip()

        if not value_text.isdigit():
            raise ValueError(f"{category} must be a whole number from 0 to 100.")

        score = int(value_text)

        if score < 0 or score > 100:
            raise ValueError(f"{category} must be between 0 and 100.")

        requested_scores.append(score)

    # Ask for the number of recommendations
    k_text = input("How many recommendations (K)? ").strip()

    if not k_text.isdigit():
        raise ValueError("K must be a positive whole number.")

    K = int(k_text)

    if K < 1 or K > len(style_scores_df):
        raise ValueError(f"K must be between 1 and {len(style_scores_df)}.")

    # Convert the player style scores into a feature matrix
    X_style = style_scores_df.to_numpy()

    # Convert the user's requested scores into a 2D query matrix
    query_vector = np.array([requested_scores])     # Use only 1 [] since requested_scores is a list which contains [], resulting in [[]] (2D)

    # Search the four-score space using Euclidean distance.
    knn_model = NearestNeighbors(
        n_neighbors=K,
        metric="euclidean",
        algorithm="brute"
    )

    knn_model.fit(X_style)

    distances, indices = knn_model.kneighbors(query_vector)

    # Map neighbor row indices back to the aligned player names.
    custom_neighbors = []

    for i in range(K):
        candidate_index = indices[0][i]
        distance = distances[0][i]

        candidate_name = player_info_df.iloc[candidate_index]["Player"]

        custom_neighbors.append((candidate_name, distance))


    custom_neighbors_df = pd.DataFrame(custom_neighbors, columns=["Player", "EuclideanDistance"])

    print()       # Newline

    print(f"Your requested profile: {requested_scores}")
    print(f"Top {K} players matching your custom profile:")
    print(custom_neighbors_df.round(4).to_string(index=False))



# Evaluation 1 — Position Agreement as K Decreases
def Position_Agreement_at_K():
    X = outfield_features_df.to_numpy()

    if len(player_info_df) != len(outfield_features_df):
        raise ValueError("The player information and feature rows are not aligned.")

    # Read the known position labels, including multi-position players.
    player_positions = []

    for position in player_info_df["Pos"]:
        position_codes = position.replace(" ", "").split(",")
        player_positions.append(set(position_codes))

    # Find neighbors for every query player, without position filtering
    K_values = [25, 20, 15, 10, 7, 5, 3]

    knn_model = NearestNeighbors(
        n_neighbors=max(K_values) + 1,
        metric="euclidean",
        algorithm="brute"
    )

    knn_model.fit(X)
    distances, indices = knn_model.kneighbors(X)

    # Count how often neighbors share a playing position with the query
    match_counts = [0] * len(K_values)      # Starts with five zeros, one counter for each K value

    # Outer loop selects each player as a query
    for query_index in range(len(player_info_df)):
        neighbor_indices = []

        # First inner loop collects the query player neighbors while excluding the query player itself
        for candidate_index in indices[query_index]:
            if candidate_index != query_index:
                neighbor_indices.append(candidate_index)

        # Second inner loop iterates with different values of k one at a time
        for k_index in range(len(K_values)):
            K = K_values[k_index]
            matching_neighbors = 0

            # First inner-inner loop checks only the first K recommended players
            for candidate_index in neighbor_indices[:K]:
                shared_positions = player_positions[query_index].intersection(player_positions[candidate_index])    # Finds the elements common to two or more sets

                # If the intersection contains at least one position, we count the recommendation as a positional match
                if len(shared_positions) > 0:
                    matching_neighbors += 1

            match_counts[k_index] += matching_neighbors


    # Convert agreement counts into percentages
    num_players = len(player_info_df)
    knn_agreement = []

    for k_index in range(len(K_values)):
        K = K_values[k_index]
        percentage = 100 * match_counts[k_index] / (num_players * K)
        knn_agreement.append(percentage)

        print(f"Position agreement at K={K}: {percentage:.2f}%")

    # Compare against randomly selected other players (expected agreement)
    random_matches = 0

    for query_index in range(num_players):
        for candidate_index in range(num_players):
            if candidate_index == query_index:
                continue

            shared_positions = player_positions[query_index].intersection(player_positions[candidate_index])

            if len(shared_positions) > 0:
                random_matches += 1

    random_agreement = 100 * random_matches / (num_players * (num_players - 1))

    print(f"Expected agreement for random recommendations: {random_agreement:.2f}%")

    # Save our first KNN evaluation figure
    plot.figure(figsize=(8, 5))
    plot.plot(K_values, knn_agreement, marker="o", label="KNN recommendations")
    plot.axhline(random_agreement, linestyle="--", label="Random recommendations (expected)")

    plot.xticks(K_values)
    plot.ylim(0, 100)
    plot.xlabel("Number of neighbors (K)")
    plot.ylabel("Position agreement (%)")
    plot.title("PlayerFit: Position Agreement at K (Unfiltered KNN)")
    plot.grid(alpha=0.3)
    plot.legend()
    plot.tight_layout()

    plot.savefig(plotsFolder / "knn_position_agreement.png", dpi=160)
    plot.close()


def Feature_Similarity():
    X = outfield_features_df.to_numpy()

    # Find the selected player's position in the feature matrix
    selected_player = "Virgil van Dijk"

    matching_players_df = player_info_df.loc[player_info_df["Player"] == selected_player]

    if len(matching_players_df) != 1:
        raise ValueError("Expected exactly one matching player: " + selected_player)
    
    selected_index = matching_players_df.index[0]

    # Find the nearest OTHER player using unfiltered KNN
    knn_model = NearestNeighbors(
        n_neighbors=2, 
        metric="euclidean",
        algorithm="brute"
    )

    knn_model.fit(X)

    distances, indices = knn_model.kneighbors(X[[selected_index]])

    for i in range(len(indices[0])):
        candidate_index = indices[0][i]

        if candidate_index != selected_index:
            nearest_index = candidate_index
            nearest_distance = distances[0][i]

            break

    nearest_player = player_info_df.iloc[nearest_index]["Player"]

    query_vector = X[selected_index]
    neighbor_vector = X[nearest_index]

    # Show every feature and the absolute difference between the players
    comparison_df = pd.DataFrame({
        "Feature": outfield_features_df.columns,
        selected_player: query_vector,
        nearest_player: neighbor_vector,
        "AbsoluteDifference": np.abs(query_vector - neighbor_vector)
    })

    print(f"Closest player to {selected_player}: {nearest_player}")
    print(f"Euclidean distance (all model features): {nearest_distance:.4f}")
    print(comparison_df.round(3).to_string(index=False))

    # Plot the two standardized 16-feature profiles side by side.
    feature_names = outfield_features_df.columns
    positions = np.arange(len(feature_names))

    plot.figure(figsize=(13, 8))
    plot.barh(positions - 0.2, query_vector, height=0.4, label=selected_player)
    plot.barh(positions + 0.2, neighbor_vector, height=0.4, label=nearest_player)
    plot.yticks(positions, feature_names)
    plot.axvline(0, linewidth=1)
    plot.xlabel("Standardized feature value (Z-score)")
    plot.title(f"PlayerFit: Feature Comparison — {selected_player} vs. {nearest_player}")
    plot.legend()
    plot.tight_layout()
    plot.savefig(plotsFolder / "knn_feature_comparison.png", dpi=160)
    plot.close()


def evaluate_position_agreement():
    # ============================================================
    # STEP 1 — LOAD THE PROCESSED PLAYER INFORMATION AND FEATURES
    # ============================================================


    # Convert the feature DataFrame into a NumPy matrix for KNN
    X = outfield_features_df.to_numpy()

    # Safety check: both files must have the same number of players
    if len(player_info_df) != len(outfield_features_df):
        raise ValueError("The player information and feature rows are not aligned.")

    # ============================================================
    # STEP 2 — DEFINE THE K VALUES WE WANT TO TEST
    # ============================================================

    K_values = [25, 20, 15, 10, 7, 5, 3]

    # ============================================================
    # STEP 3 — PREPARE PLAYER POSITION SETS
    # ============================================================
    # Example:
    # "DF,MF"  --> {"DF", "MF"}
    # "FW"     --> {"FW"}

    player_positions = []

    for position_text in player_info_df["Pos"]:
        position_codes = position_text.replace(" ", "").split(",")
        position_set = set(position_codes)
        player_positions.append(position_set)

    # ============================================================
    # STEP 4 — FIT KNN ONCE USING THE LARGEST K
    # ============================================================
    # We request max(K_values) + 1 because each player will return
    # themselves as the closest neighbor, and we want to exclude that.

    largest_K = max(K_values)

    knn_model = NearestNeighbors(
        n_neighbors=largest_K + 1,
        metric="euclidean",
        algorithm="brute"
    )

    knn_model.fit(X)

    # Get neighbors for every player in the dataset
    distances, indices = knn_model.kneighbors(X)

    # ============================================================
    # STEP 5 — CALCULATE POSITION AGREEMENT FOR EACH K
    # ============================================================

    agreement_percentages = []

    for K in K_values:
        total_matches = 0
        total_recommendations = len(player_info_df) * K

        # Go player by player
        for query_index in range(len(player_info_df)):
            neighbor_indices = []

            # Build the recommendation list while excluding the player themself
            for candidate_index in indices[query_index]:
                if candidate_index != query_index:
                    neighbor_indices.append(candidate_index)

            # Keep only the top K neighbors
            top_k_neighbors = neighbor_indices[:K]

            # Count how many share at least one position with the query player
            for candidate_index in top_k_neighbors:
                shared_positions = player_positions[query_index].intersection(player_positions[candidate_index])

                if len(shared_positions) > 0:
                    total_matches += 1

        # Convert the result into a percentage
        agreement_percentage = 100 * total_matches / total_recommendations
        agreement_percentages.append(agreement_percentage)

        print(f"K = {K}: Position Agreement = {agreement_percentage:.2f}%")

    # ============================================================
    # STEP 6 — CREATE A DATAFRAME OF THE RESULTS
    # ============================================================

    results_df = pd.DataFrame({
        "K": K_values,
        "PositionAgreementPercent": agreement_percentages
    })

    print("\nEvaluation Results:")
    print(results_df.round(2).to_string(index=False))

    # ============================================================
    # STEP 7 — SAVE THE RESULTS TABLE
    # ============================================================

    outputFolder = os.path.join(currentDirectory, "evaluation_outputs")
    os.makedirs(outputFolder, exist_ok=True)

    results_df.to_csv(
        os.path.join(outputFolder, "position_agreement_descendingK.csv"),
        index=False
    )

    # ============================================================
    # STEP 8 — PLOT THE RESULTS
    # ============================================================

    plotsFolder = os.path.join(currentDirectory, "results")
    os.makedirs(plotsFolder, exist_ok=True)

    plot.figure(figsize=(8, 5))
    plot.plot(
        results_df["K"],
        results_df["PositionAgreementPercent"],
        marker="o"
    )

    plot.xlabel("Number of Neighbors (K)")
    plot.ylabel("Position Agreement (%)")
    plot.title("PlayerFit: Position Agreement as K Decreases")
    plot.grid(alpha=0.3)
    plot.tight_layout()

    plot.savefig(
    os.path.join("results", "knn_position_agreement_descendingK.png"),
    dpi=160)

    plot.show()


#function to call in app
def get_knn_recommendations(player_name):

    # Convert standardized features to a numerical matrix
    X = outfield_features_df.to_numpy()

    # Find the matching player record
    matching_players_df = player_info_df.loc[
        player_info_df["Player"].str.casefold()
        == player_name.casefold()
    ]

    # Handle incorrect input
    if len(matching_players_df) == 0:
        raise ValueError(
            "Error! Player not found: " + player_name
        )

    if len(matching_players_df) > 1:
        raise ValueError(
            "Error! More than one player has that name: "
            + player_name
        )

    selected_index = matching_players_df.index[0]

    target_player = matching_players_df.iloc[0]

    # We want the top 3 replacement players
    K = 3

    # Request K+1 because the selected player is also stored in X
    knn_model = NearestNeighbors(
        n_neighbors=K + 1,
        metric="euclidean",
        algorithm="brute"
    )

    # Store the player feature vectors
    knn_model.fit(X)

    # Find the nearest neighbors
    distances, indices = knn_model.kneighbors(
        X[[selected_index]]
    )

    # Store the recommendations
    recommendations = []

    for i in range(len(indices[0])):

        candidate_index = indices[0][i]
        distance = distances[0][i]

        # Do not recommend the selected player
        if candidate_index == selected_index:
            continue

        candidate = player_info_df.iloc[
            candidate_index
        ].copy()

        candidate["Distance"] = distance

        recommendations.append(candidate)

    # Convert recommendations into a DataFrame
    recommendations_df = pd.DataFrame(
        recommendations
    ).head(3)

    return target_player, recommendations_df


def main():

    # Run KNN evaluation
    evaluate_position_agreement()

    print()       # Newline

    # Call KNN Brute Force Technique
    #KNN_Brute_Force()

    print()       # Newline

    # Call KNN Scikit Learn Technique
    #KNN_Scikit_Learn()

    print()       # Newline
    
    # Call K Nearest Neighbors Input only
    K_Nearest_Neighbors_Input()

    print()       # Newline

    # Call K Nearest Neighbors
    #K_Nearest_Neighbors_Position()

    print()       # Newline

    # Call K Nearest Neighbors Custom
    #K_Nearest_Neighbors_Custom()

    print()       # Newline


if __name__ == "__main__":
    main()
