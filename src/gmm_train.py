# Import the Gaussian Mixture Model from scikit-learn
from sklearn.mixture import GaussianMixture


from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt



# Pandas lets us read and work with the CSV data
import pandas as pd
import os
import numpy as np
from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import silhouette_score, silhouette_samples





# Load the corrected dataset with the two Vitinhas separated
df = pd.read_csv("data/players_combined_corrected.csv")

#Check why we have two Vitinha's

# Start Check: Vitinha identity collision
# Inspect Vitinha's combined record for a possible identity collision
vitinha_rows = df[
    df["Player"].str.strip().str.casefold() == "vitinha"
]

print("\nVitinha identity check:")

print(
    vitinha_rows[
        ["Player", "Nation", "Born", "Squad", "Pos", "Min"]
    ].to_string(index=False)
)
#End check:

# Check how many players and columns were loaded
print("Dataset shape:", df.shape)

# Display a few players to confirm we loaded the correct file
print(df[["Player", "Pos", "Min"]].head())


# Exclude goalkeepers from our outfield-player model
df = df[~df["Pos"].str.contains("GK", na=False)].copy()

# Keep players with at least 450 minutes across their combined squads
df = df[df["Min"] >= 900].copy()

# Renumber the remaining rows from zero
df = df.reset_index(drop=True)

# Check how many players remain
print("Players remaining:", len(df))
print(df[["Player", "Pos", "Min"]].head())

# These columns contain totals across the player's season
# per_90_columns = [
#     "Gls", "Ast", "xG", "xAG", "Sh", "SoT", "PrgP", "PrgR", "KP", "PPA",
#     "SCA", "GCA",
#     "Tkl", "TklW", "Int", "Clr",
#     "Carries", "CPA", "Rec",
# ]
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



# Convert each total into a rate per 90 minutes
for column in per_90_columns:
    df[f"{column}_per90"] = df[column] / df["Min"] * 90

# Check a few of the new statistics
print(
    df[["Player", "Min", "Gls_per90", "PrgP_per90", "Tkl_per90"]]
    .head()
    .round(2)
)

# Start with age and the percentage/efficiency statistics
# feature_columns = [
#     "Age",
#     "Cmp%",
#     "SoT%",
#     "G/Sh",
#     "G/SoT",
#     "Tkl%",
#     "Succ%",
#     "Won%",
#     # Already calculated per 90: use directly without another conversion
#     "G+A-PK",
# ]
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

# # Add the per-90 statistics we created in the previous step
# for column in per_90_columns:
#     feature_columns.append(f"{column}_per90")

# Create a separate table containing only the model inputs
X = df[feature_columns].copy()

# Check the input dimensions and missing values
print("Model input shape:", X.shape)
print("\nMissing values:")
print(X.isna().sum())

# Treat any infinite values as missing values
X = X.replace([np.inf, -np.inf], np.nan)

# Set up the rule: replace missing values with each column's median
imputer = SimpleImputer(strategy="median")

# Learn the medians and fill the missing values
X_imputed = imputer.fit_transform(X)

# Confirm that no missing values remain
print("Missing values remaining:", np.isnan(X_imputed).sum())
print("Shape after filling:", X_imputed.shape)


# Set up the scaler
scaler = StandardScaler()

# Learn each feature's mean and standard deviation,
# then use them to standardize the values
X_scaled = scaler.fit_transform(X_imputed)

# Check that the number of players and features stayed the same
print("Standardized input shape:", X_scaled.shape)

# Check the first feature: Age
print("Age mean after scaling:", X_scaled[:, 0].mean().round(3))
print("Age standard deviation:", X_scaled[:, 0].std().round(3))



##till here, we have prepared the data for modeling. Now we will configure the Gaussian Mixture Model (GMM) to cluster the players based on their features.
##I am learning how to implement the GMM in Python using the scikit-learn library. The GMM is a probabilistic model that assumes that the data is generated from a mixture of several Gaussian distributions with unknown parameters. It can be used for clustering, density estimation, and anomaly detection.


# Configure the model

# The number of clusters (components) is set to 10, which means we want to group the players into 10 different clusters based on their features.
# The covariance_type is set to "diag", which means that each cluster will have its own diagonal covariance matrix. This allows for different variances in each feature for each cluster, but assumes that the features are uncorrelated within each cluster.
# The random_state is set to 42 to ensure that the results are reproducible. This means that every time we run the code, we will get the same clustering results.
# The n_init is set to 3, which means that the algorithm will run 3 times with different initializations and choose the best result based on the log-likelihood. This helps to avoid local optima and improve the clustering results.
# The max_iter is set to 300, which means that the algorithm will run for a maximum of 300 iterations for each initialization. If the algorithm converges before reaching this limit, it will stop early.
# Provisional configuration selected from our comparisons
gmm = GaussianMixture(n_components=16, covariance_type="full", random_state=42, n_init=3, max_iter=300,)


# Fit the model to the standardized input data
gmm.fit(X_scaled)

# Predict the cluster labels for each player based on the fitted model

#This line asks the trained GMM to choose one group for each player, then saves that group number in your table.
df["GMM_Cluster"] = gmm.predict(X_scaled)




# #The block answers two different questions:
# Question	                                                                Metrics
# Are the assigned groups compact and separated?	                        Silhouette
# How well do the learned probability distributions fit the data?	Log-likelihood, AIC, BIC

# ---------------------------------------------------------
# Evaluate the fitted GMM
# ---------------------------------------------------------
# Use the same standardized features used to train the model.
# This block evaluates the existing model; it does not retrain it.

# Assign each player to their most probable GMM group.
#For every player, predict() selects the group with the highest membership probability.
labels = gmm.predict(X_scaled)



#Start: Silhouette score
# Silhouette requires at least two occupied groups,
# but fewer groups than the total number of players.

#Count the occupied groups
number_of_groups = len(set(labels))


#There must be at least two occupied groups. Otherwise, there is no other group to compare against.
#There must be fewer groups than players. Silhouette is undefined when every player has their own separate group.
# #Result	Meaning
# Near 1	Strong separation
# Near 0	Own and competing groups are similarly close
# Negative	The competing group is closer on average
if 2 <= number_of_groups < len(X_scaled):
    silhouette = silhouette_score(
        X_scaled,
        labels,
        metric="euclidean"
    )
else:
    silhouette = None

# Average log-likelihood: how well the model explains
# each player's statistical profile, averaged across players.

# This evaluates something different from silhouette.

# Instead of asking:
# “Are the groups separated?”

# It asks:
# “How well does the complete mixture of learned distributions explain these player profiles?”
#Each player is evaluated against the whole mixture, accounting for its component weights, means, and covariances—not just their assigned group.
# For illustration:
# Player	Hypothetical log-likelihood
# A	−18
# B	−21
# C	−24


# The average is:
# \[
# \frac{-18-21-24}{3}=-21
# \]
#−18 is better than −21.

average_log_likelihood = gmm.score(X_scaled)

# AIC and BIC balance model fit against model complexity.
#These evaluate fit while penalizing complexity.

aic = gmm.aic(X_scaled)
bic = gmm.bic(X_scaled)

# Display the model configuration and evaluation results.
print("\nGMM evaluation — training data")
print(f"Number of components: {gmm.n_components}")
print(f"Covariance type: {gmm.covariance_type}")

if silhouette is not None:
    print(f"Silhouette score: {silhouette:.4f}")
else:
    print("Silhouette score: unavailable for these group assignments")

print(f"Average log-likelihood: {average_log_likelihood:.4f}")
print(f"AIC: {aic:.2f}")
print(f"BIC: {bic:.2f}")


#graphs
# Visual feature	What it means
# Section’s vertical height	Number of players assigned to that group
# Horizontal extent at each player’s row	That player’s silhouette score
# Area extending right of zero	Players are closer, on average, to their own group
# Area extending left of zero	Players are closer, on average, to another group
# Red dashed line	Overall average silhouette score
# ---------------------------------------------------------
# Visualize silhouette scores for each GMM group
# ---------------------------------------------------------

# Only draw the plot if silhouette could be calculated.
if silhouette is not None:

    # Get an individual silhouette score for EVERY player.
    # The earlier silhouette_score() returned just the average.
    player_scores = silhouette_samples(
        X_scaled,
        labels,
        metric="euclidean"
    )

    # Make sure labels are stored as a NumPy array.
    plot_labels = np.asarray(labels)

    # Create the figure and its plotting area.
    fig, ax = plt.subplots(figsize=(10, 8))

    # Leave a small gap at the bottom of the chart.
    y_start = 10

    # Store where each group's label should appear.
    tick_positions = []
    tick_labels = []

    # Draw one section for each occupied group.
    for group in np.unique(plot_labels):

        # Select the silhouette scores for this group's players.
        group_scores = player_scores[plot_labels == group]

        # Sort them so the group's shape is easy to read.
        group_scores = np.sort(group_scores)

        # Give every player one vertical position.
        y_end = y_start + len(group_scores)
        y_positions = np.arange(y_start, y_end)

        # Fill the area between zero and each player's score.
        ax.fill_betweenx(
            y_positions,
            0,
            group_scores,
            alpha=0.7
        )

        # Position the group label halfway through its section.
        tick_positions.append((y_start + y_end - 1) / 2)
        tick_labels.append(f"Group {group}")

        # Leave a gap before drawing the next group.
        y_start = y_end + 10

    # Show the overall average as a dashed vertical line.
    ax.axvline(
        silhouette,
        color="red",
        linestyle="--",
        label=f"Overall average: {silhouette:.3f}"
    )

    # Mark zero: the boundary between positive and negative scores.
    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels)

    ax.set_xlim(-1, 1)
    ax.set_ylim(0, y_start)

    ax.set_xlabel("Silhouette score")
    ax.set_ylabel("GMM group — each section contains its players")
    ax.set_title("GMM silhouette analysis")

    ax.legend()
    fig.tight_layout()

    results_folder = os.path.join(os.getcwd(), "results")
    os.makedirs(results_folder, exist_ok=True)

    fig.savefig(
        os.path.join(results_folder, "gmm_silhouette_analysis.png"),
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
#End: Silhouette score




# #New Evaluation:
# # Evaluation: How often does the group filter exclude close matches?
# # We’ll repeat the Salah–Caicedo–Collins comparison automatically for every eligible player.
# #Check Start:
# # ---------------------------------------------------------
# # EVALUATION: Does the GMM filter exclude close matches?
# # ---------------------------------------------------------

# # Extract information in the same row order as X_scaled
# # These give us each player’s:
# # - Assigned GMM group.
# # - Identity key.
# group_labels = df["GMM_Cluster"].to_numpy()
# identity_keys = df["Identity_Key"].to_numpy()

# # Store how many global top-three matches each player retains
# retained_counts = []


# # Evaluate every eligible player automatically
# for player_index in range(len(df)):

#     # Compare this player's standardized features with every player
#     distances = np.linalg.norm(
#         X_scaled - X_scaled[player_index],
#         axis=1,
#     )

#     # Exclude the selected identity from its own recommendations.
#     # Infinite distance prevents those records from being selected.
#     same_identity = identity_keys == identity_keys[player_index]
#     distances[same_identity] = np.inf

#     # Find the three closest players WITHOUT a group restriction
#     closest_indices = np.argsort(distances)[:3]

#     # Check which of those three share the target player's group
#     retained = (
#         group_labels[closest_indices] == group_labels[player_index]
#     ).sum()

#     retained_counts.append(int(retained))


# # Count how many players retained 3, 2, 1 or 0 closest matches
# retention_summary = (
#     pd.Series(retained_counts)
#     .value_counts()
#     .reindex([3, 2, 1, 0], fill_value=0)
# )

# retention_summary.index.name = "Closest_matches_retained"
# retention_summary.name = "Number_of_players"

# print("\nEffect of the GMM group filter:")
# print(retention_summary.to_string())

# # Count players for whom at least one closest match was excluded
# players_affected = (np.array(retained_counts) < 3).sum()

# print(
#     f"\nPlayers losing at least one closest match: "
#     f"{players_affected} out of {len(df)}"
# )
# #Check End

#What happend
#This shows that the same-group restriction frequently excludes close statistical matches.

#Closest matches retained	Players	Percentage
# All3	                     661	    36.6%
# 2	                         546	    30.2%
# 1	                         341	    18.9%
# None	                     258	    14.3%

# For 63.4% of players, the filter excludes at least one of their three closest profiles.



#Example to visaulize
#Player A 
#Membership probabilities: [0.10, 0.20, 0.70]
#Predicted cluster: 2 (the group with the highest probability)
#save the predicted cluster labels in the original DataFrame as a new column called "GMM_Cluster". Each player will be assigned to one of the 10 clusters based on their features.


# #Check if we are picking the right number of GMM groups

# #Check start:

# # ---------------------------------------------------------
# # EVALUATION: Compare different numbers of GMM groups
# # ---------------------------------------------------------

# # Store the results from each configuration
# group_count_results = []


# # Test four possible numbers of groups
# # Extend the search because the previous winner was at the upper boundary
# for number_of_groups in [12, 14, 16]:

#     # Show progress while the models train
#     print(f"\nTesting {number_of_groups} groups...", flush=True)

#     # Our existing model already has 10 groups,
#     # so reuse it instead of training that configuration again.
#     if number_of_groups == 10:
#         test_model = gmm

#     else:
#         # Keep all other settings identical to the original model
#         test_model = GaussianMixture(
#             n_components=number_of_groups,
#             covariance_type="diag",
#             random_state=42,
#             n_init=3,
#             max_iter=300,
#         )

#         # Train this trial model on the same standardized data
#         #this learns the model.
#         test_model.fit(X_scaled)

#     # Record the group count, BIC score and convergence status
#     group_count_results.append({
#         "Groups": number_of_groups,
#         "BIC": test_model.bic(X_scaled), #evaluates its statistical fit and complexity directly from the data. BIC does not require us to generate or store winning group labels.
#         "Converged": test_model.converged_,
#     })


# # Convert the collected results into a readable table
# group_count_results = pd.DataFrame(group_count_results)

# print("\nGMM group-count comparison:")

# # Show configurations from lowest to highest BIC
# print(
#     group_count_results
#     .sort_values("BIC")
#     .round({"BIC": 2})
#     .to_string(index=False)
# )

# #Check done


# #Check the covariance
# #Check start:
# #Compare "diag" and "full" covariance
# # ---------------------------------------------------------
# # EVALUATION: Compare covariance types using 16 groups
# # ---------------------------------------------------------

# covariance_results = []

# for covariance_setting in ["diag", "full"]:
#     print(
#         f"\nTesting 16 groups with {covariance_setting} covariance...",
#         flush=True,
#     )

#     # Keep the group count and other settings fixed.
#     # Only change the covariance structure.
#     trial_model = GaussianMixture(
#         n_components=16,
#         covariance_type=covariance_setting,
#         random_state=42,
#         n_init=3,
#         max_iter=300,
#     )

#     trial_model.fit(X_scaled)

#     # Record the results without replacing our main model
#     covariance_results.append({
#         "Covariance": covariance_setting,
#         "BIC": trial_model.bic(X_scaled),
#         "Converged": trial_model.converged_,
#     })

# covariance_results = pd.DataFrame(covariance_results)

# print("\nCovariance comparison:")

# print(
#     covariance_results
#     .sort_values("BIC")
#     .round({"BIC": 2})
#     .to_string(index=False)
# )
# #Check end

#IMPORTANT: from the checks we choose 16 and full


# Examine start:
# Examine the statistical profile of each group

# Display GMM’s learned centers for five statistics.
# The centers are the mean values of each feature for each cluster, in the standardized space.
# Why: To understand what distinguishes the groups—for example, whether one has higher defensive activity and another higher attacking output.

# Create a readable table of GMM's learned group centers
group_profiles = pd.DataFrame(
    gmm.means_,
    columns=feature_columns,
)

group_profiles.index.name = "Group"

# Show five statistics to keep the initial comparison manageable
print("\nLearned group profiles:")

print(
    group_profiles[
        ["Gls_per90", "PrgP_per90", "Tkl_per90", "Int_per90", "Cmp%"]
    ].round(2)
)

#Examine done


#Another Examine Start:
#Look at actual players in each group

# Sort players by group, then by minutes played within each group
sorted_players = df.sort_values(
    ["GMM_Cluster", "Min"],
    ascending=[True, False],
)

# Select three high-minute examples from each group
group_examples = sorted_players.groupby("GMM_Cluster").head(3)

print("\nThree high-minute examples per group:")

print(
    group_examples[
        ["GMM_Cluster", "Player", "Pos", "Min"]
    ].to_string(index=False)
)

#Examine done

# Check how many players were assigned to each cluster
print("\nPlayers per cluster:")
print(df["GMM_Cluster"].value_counts().sort_index())

## Check the model's convergence status
print("Training converged:", gmm.converged_)

# Show how many iterations the retained training run used
print("Iterations used by the retained run:", gmm.n_iter_)

#Start: Graph the number of players assigned to each GMM group

# Count players assigned to each group.
# Include all components, even if none received a winning assignment.
group_counts = (
    df["GMM_Cluster"]
    .value_counts()
    .reindex(range(gmm.n_components), fill_value=0)
    .sort_index()
)

# Draw one bar for each group
plt.figure(figsize=(9, 4))

plt.bar(group_counts.index, group_counts.values)

plt.xlabel("GMM group")
plt.ylabel("Number of players")
plt.title("Players assigned to each GMM group")

# Display every group number along the horizontal axis
plt.xticks(range(gmm.n_components))

plt.tight_layout()
plt.show()

#End



#uses that trained model to calculate each player’s membership probabilities.
probabilities = gmm.predict_proba(X_scaled)
#what this does:
##Given this player’s statistics, how much membership probability should each group receive?
#Ex:
#For illustration, imagine a model with only three groups:
#Player	Group 0	Group 1	Group 2
#Player A	0.80	0.15	0.05
#Player B	0.10	0.85	0.05
#Player C	0.45	0.50	0.05

#Each row adds up to approximately 1, meaning 100%.

#Player A fits Group 0 most strongly. Player C is less clearly separated between Groups 0 and 1.
#The model has 10 groups, so it calculates 10 probabilities for every player.

#The array dimensions are (number of players, number of groups). Each row corresponds to a player, and each column corresponds to a group. The values in the array represent the probability that each player belongs to each group.

# One row per player, one column per GMM component
print("Probability table shape:", probabilities.shape)

# Check that each player's probabilities add up to approximately 1
print(
    "All probability rows sum to 1:",
    np.allclose(probabilities.sum(axis=1), 1.0),
)

# Show the first player's name
print("\nPlayer:", df.iloc[0]["Player"])

# Turn that player's probabilities into a readable list
player_probabilities = pd.Series(
    probabilities[0],
    name="Membership probability",
)

# Display the most probable groups first
print(player_probabilities.sort_values(ascending=False).round(3))

# predict vs predict_proba
#Ex:
#Group 0: 0.10
#Group 1: 0.20
#Group 2: 0.70

#predict -> Group 2
#predict_proba -> [0.10, 0.20, 0.70]

#Start: Graph the membership probabilities for the first player in the dataset
#Does this player strongly fit one component, or does the model divide their membership across several components?

# Convert probabilities into percentages for the graph
membership_percentages = player_probabilities * 100

# Draw one bar for each group, keeping group-number order
membership_percentages.sort_index().plot(
    kind="bar",
    figsize=(9, 4),
)

plt.xlabel("GMM group")
plt.ylabel("Membership probability (%)")

# Use the same 0–100 scale for every player
plt.ylim(0, 100)

# Include the player name so we know whose memberships we are viewing
plt.title(f"GMM memberships: {df.iloc[0]['Player']}")

# Keep the group numbers horizontal
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()

#End


#Start:
#Another example: This code checks whether most players strongly belong to one group, or whether their membership is spread across several groups.


# Find each player's largest membership probability.
# Example: [0.20, 0.70, 0.10] becomes 0.70.

highest_membership = probabilities.max(axis=1)

#EX:
#Player	Group 0	Group 1	Group 2
#A	0.99	0.005	0.005
#B	0.55	0.40	0.05
#C	0.10	0.20	0.70

#Results:
#Player A → 0.99
#Player B → 0.55
#Player C → 0.70


# Create a readable summary for all players
membership_summary = pd.DataFrame({
    "Player": df["Player"],
    "Group": df["GMM_Cluster"],
    "Highest_membership": highest_membership,
})

#Output
#Player	Group	Highest_membership
#A	0	0.99
#B	0	0.55
#C	2	0.70

# Players with smaller maximum probabilities have more divided memberships
print("\nPlayers with the most divided memberships:")

print(
    membership_summary
    .sort_values("Highest_membership")
    .head(10)
    .round({"Highest_membership": 6})
    .to_string(index=False)
)

# Count how often one group receives over 99% membership
strong_assignments = (highest_membership > 0.99).sum()

print(
    f"\nPlayers with over 99% membership in one group: "
    f"{strong_assignments} out of {len(df)}"
)
#End


#Save the trained model and everything needed for recommendations
import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump({
    "gmm": gmm,
    "imputer": imputer,
    "scaler": scaler,
    "feature_columns": feature_columns,
    "df": df,
    "X_scaled": X_scaled,
}, "models/gmm_model.joblib")

print("\nGMM model saved to models/gmm_model.joblib")
