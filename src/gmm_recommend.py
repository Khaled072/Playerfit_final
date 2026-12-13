# Import the saved GMM model
import joblib

# Pandas lets us work with the saved player data
import pandas as pd

import numpy as np


# Load the trained model and everything needed for recommendations
saved_gmm = joblib.load("models/gmm_model.joblib")

gmm = saved_gmm["gmm"]
imputer = saved_gmm["imputer"]
scaler = saved_gmm["scaler"]
feature_columns = saved_gmm["feature_columns"]
df = saved_gmm["df"]
X_scaled = saved_gmm["X_scaled"]


#to call in app
def get_gmm_recommendations(player_name):

    #search dataset for the player name, ignoring case and whitespace
    matches = df[
        df["Player"].str.strip().str.casefold()
        == player_name.strip().casefold()
    ]

    # Stop if no eligible player matches
    if matches.empty:
        raise ValueError(
            "Player not found. Check the spelling."
        )

    # Avoid confusing different players who share the same name
    if len(matches) > 1:
        raise ValueError(
            "Multiple players match. We need to select one."
        )

    # Save the selected player's row number and information
    target_index = matches.index[0]

    target_player = df.loc[target_index]

    # Consider players from all positions.
    # Exclude the selected player so they cannot recommend themselves.
    candidates = df[
        df["Identity_Key"] != target_player["Identity_Key"]
    ].copy()

    # Get the selected player's most probable GMM group
    target_group = target_player["GMM_Cluster"]

    # Keep candidates with the same most probable group.
    # Position is not used as a filter.
    group_candidates = candidates[
        candidates["GMM_Cluster"] == target_group
    ].copy()

    # Stop if no other players belong to the selected group
    if group_candidates.empty:
        raise ValueError(
            "No other players were found in this GMM group."
        )

    # Get the selected player's standardized features
    target_stats = X_scaled[target_index]

    # Get the standardized features for the shortlisted candidates
    candidate_stats = X_scaled[
        group_candidates.index
    ]

    # Calculate Euclidean distance from every candidate to the target
    group_candidates["Distance"] = np.linalg.norm(
        candidate_stats - target_stats,
        axis=1,
    )

    # Sort from smallest to largest distance and keep up to three players
    top_three = group_candidates.sort_values(
        "Distance"
    ).head(3)

    return target_player, top_three


if __name__ == "__main__":

    #choose player to replace ex: salah retired we want to replace him with a player that has similar stats and position

    #step 10
    # Ask which player the user wants to replace
    player_name = input("\nEnter the player name: ").strip()

    #search dataset for the player name, ignoring case and whitespace
    matches = df[ df["Player"].str.strip().str.casefold() == player_name.casefold()]

    # Stop if no eligible player matches
    if matches.empty:
        raise SystemExit("Player not found. Check the spelling.")

    #this is an added mechanism we can keep it or remove it, but it is useful to avoid confusing different players who share the same name
    # Avoid confusing different players who share the same name
    if len(matches) > 1:
        print(matches[["Player", "Nation", "Born", "Squad"]])
        raise SystemExit("Multiple players match. We need to select one.")

    # Save the selected player's row number and information
    #This is not their rank, group number, or permanent identity. It identifies their row in our current table.
    target_index = matches.index[0]

    #If target_index is 125, this retrieves row 125 from df.
    target_player = df.loc[target_index]

    # Confirm the selection
    print("\nSelected player:")
    print(target_player[["Player", "Pos", "Squad", "GMM_Cluster"]])
    #step 10 end

    # # Convert a position string into individual position codes.
    # # Example: "DF | DF,MF" becomes {"DF", "MF"}.
    # def get_positions(position_text):
    #     position_text = position_text.replace("|", ",")
    #
    #     positions = set()
    #
    #     for position in position_text.split(","):
    #         position = position.strip()
    #
    #         if position:
    #             positions.add(position)
    #
    #     return positions
    #
    #
    # # Get the selected player's positions
    # target_positions = get_positions(target_player["Pos"])
    #
    #
    # # Check whether a candidate shares at least one position
    # def has_compatible_position(position_text):
    #     candidate_positions = get_positions(position_text)
    #
    #     return bool(
    #         target_positions.intersection(candidate_positions)
    #     )
    #
    #
    # # Check every player's position
    # position_matches = df["Pos"].apply(has_compatible_position)
    #
    # # Exclude the selected player using their identity key
    # different_player = (
    #     df["Identity_Key"] != target_player["Identity_Key"]
    # )
    #
    # # Keep only compatible players other than the selected player
    # candidates = df[
    #     position_matches & different_player
    # ].copy()
    #
    # print("\nCompatible candidates:", len(candidates))
    # print(candidates[["Player", "Pos", "Squad"]].head())
    #
    # # Step 11 end


    #Small step Start:
    # Consider players from all positions.
    # Exclude the selected player so they cannot recommend themselves.
    candidates = df[df["Identity_Key"] != target_player["Identity_Key"]].copy()

    print("\nCandidates available:", len(candidates))

    #Small step End

    #Step 12 Start:
    #We now have all other eligible players in candidates, regardless of position.
    #This step narrows that list to players whose most probable GMM group matches the selected player’s.

    #The player we want to replace is in a specific GMM group. We will only consider candidates who are also in that same group.
    # Get the selected player's most probable GMM group
    target_group = target_player["GMM_Cluster"]

    print("\nSelected player's GMM group:", target_group)

    # Keep candidates with the same most probable group.
    # Position is not used as a filter.
    group_candidates = candidates[candidates["GMM_Cluster"] == target_group].copy()

    #  Inspect the shortlist
    print("Candidates in the same group:", len(group_candidates))

    print(group_candidates[["Player", "Pos", "Squad", "GMM_Cluster"]].head())
    #Step 12 End


    #Step 13 Start:

    #Rank the candidates and show the top three

    #Step 12 selected the statistical group. Step 13 finds the closest individual profiles within that group

    # Stop if no other players belong to the selected group
    if group_candidates.empty:
        raise SystemExit("No other players were found in this GMM group.")

    # Get the selected player's standardized features
    target_stats = X_scaled[target_index]

    # Get the standardized features for the shortlisted candidates
    candidate_stats = X_scaled[group_candidates.index]


    # Calculate Euclidean distance from every candidate to the target
    group_candidates["Distance"] = np.linalg.norm( candidate_stats - target_stats, axis=1,)
    #Euclidean distance combines those differences into one Euclidean distance per candidate: square the differences, add them, then take the square root.

    #EX:
    #Profile	Feature 1	Feature 2
    #Selected player	0	0
    #Candidate A	1	1
    #Candidate B	3	4
    #Their distances are approximately:
    #- Candidate A: 1.41
    #- Candidate B: 5.00
    #Candidate A is closer

    # Sort from smallest to largest distance and keep up to three players
    top_three = group_candidates.sort_values("Distance").head(3)

    print(f"\nStatistically similar alternatives to {target_player['Player']}:\n")

    print(
        top_three[["Player", "Pos", "Squad", "Age", "Distance"]]
        .round({"Distance": 3})
        .to_string(index=False)
    )

    # Explain when the shortlist contains fewer than three players
    if len(top_three) < 3:
        print("\nFewer than three candidates were available in this group.")

    #Step 13 End


    #Step 14 Start:
    #Display the selected player's statistics alongside the top three candidates

    # Put the selected player first, followed by their three alternatives
    comparison_players = pd.concat([
        df.loc[[target_index]],
        top_three,
    ])

    # Show selected statistics in their original, interpretable units.
    # G+A-PK is already a per-90 rate.
    comparison_columns = [
        "Player",
        "Pos",
        "G+A-PK",
        "PrgP_per90",
        "Tkl_per90",
        "Int_per90",
        "Cmp%",
    ]

    print("\nStatistical comparison — selected player first:")

    print(
        comparison_players[comparison_columns]
        .round(2)
        .to_string(index=False)
    )

    #Step 14 End


    #Step 15 Start:
    #Does the GMM filter change the result?
    #We’ll compare the GMM-filtered recommendations against the closest players without any group restriction.

    #What is currently happening: The GMM filter restricts the candidate pool to players in the same statistical group as the selected player. This step evaluates whether that restriction changes the recommendations by comparing them to the closest players across the entire dataset, regardless of group membership.
    #What are we trying to find out?
    #One simple question:
    #Does restricting the search to Salah’s GMM group help—or does it exclude useful alternatives?

    #The proposed comparison would be:
    #Search.                 	Candidates considered
    #Our current system	      Other players in Salah’s GMM group
    #Evaluation comparison	     All other eligible players


    #If both return the same three players, GMM’s restriction made no difference for Salah.
    #if they differ, we inspect which candidates GMM excluded and whether that makes sense.


    # ---------------------------------------------------------
    # EVALUATION: Compare against an unrestricted distance baseline
    # ---------------------------------------------------------

    # Start with all other eligible players.
    # "candidates" already excludes the selected player's identity.
    baseline_candidates = candidates.copy()

    # Calculate the same distance, but without filtering by GMM group
    baseline_candidates["Distance"] = np.linalg.norm(
        X_scaled[baseline_candidates.index] - X_scaled[target_index],
        axis=1,
    )

    # Select the three closest profiles across the entire candidate pool
    baseline_top_three = baseline_candidates.sort_values("Distance").head(3)

    print("\nClosest alternatives WITHOUT the GMM group filter:")

    print(
        baseline_top_three[
            ["Player", "Pos", "GMM_Cluster", "Distance"]
        ].round({"Distance": 3}).to_string(index=False)
    )

    #Step 15 End

    #For Salah, GMM did not change the top-three recommendations. Both searches returned the same players in the same order.

    # #This tells us:
    # - The group filter kept all three closest statistical matches.
    # - It did not exclude a closer alternative for this query.
    # - It also did not demonstrate an improvement over unrestricted distance matching.

