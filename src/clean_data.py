from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------
# File locations
# ---------------------------------------------------------
# Resolve paths from the project folder so the script works
# even when it is launched from a different directory.
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "players_data_light-2024_2025.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "players_combined_corrected.csv"
)

DUPLICATE_REPORT = (
    PROJECT_ROOT
    / "results"
    / "transfer_duplicates.csv"
)

MINIMUM_MINUTES = 900


# ---------------------------------------------------------
# Helper function for combining text fields
# ---------------------------------------------------------

def combine_unique(values, separator=" | "):
    """
    Combine unique non-empty values into one text value.

    Example:
    Club A, Club B, Club A
    becomes:
    Club A | Club B
    """

    cleaned_values = (
        values.dropna()
        .astype(str)
        .str.strip()
    )

    cleaned_values = cleaned_values[
        cleaned_values != ""
    ]

    return separator.join(
        sorted(cleaned_values.unique())
    )


def main():

    # ---------------------------------------------------------
    # 1. Load the original dataset
    # ---------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    original_row_count = len(df)

    # Ensure minutes are numeric for sorting and filtering.
    df["Min"] = pd.to_numeric(
        df["Min"],
        errors="coerce",
    )

    # ---------------------------------------------------------
    # 2. Create player identity information
    # ---------------------------------------------------------
    # Use:
    # Player name + Nation + Birth year
    #
    # Position and squad are not part of the identity because
    # they can change for the same player.
    # ---------------------------------------------------------

    df["Player_Key"] = (
        df["Player"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    df["Nation_Key"] = (
        df["Nation"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    df["Born_Key"] = (
        pd.to_numeric(df["Born"], errors="coerce")
        .astype("Int64")
        .astype("string")
        .fillna("")
    )

    df["Identity_Key"] = (
        df["Player_Key"]
        + " | "
        + df["Nation_Key"]
        + " | "
        + df["Born_Key"]
    )

    # ---------------------------------------------------------
    # 3. Protect incomplete identities
    # ---------------------------------------------------------
    # Give incomplete identities their own unique key so they
    # are not accidentally combined with another player.
    # ---------------------------------------------------------

    incomplete_identity = (
        (df["Player_Key"] == "")
        | (df["Nation_Key"] == "")
        | (df["Born_Key"] == "")
    )

    incomplete_rows = df.index[incomplete_identity]

    df.loc[incomplete_identity, "Identity_Key"] = [
        f"UNMATCHED_ROW_{row_number}"
        for row_number in incomplete_rows
    ]

    # ---------------------------------------------------------
    # Separate two different players with matching identity fields
    # ---------------------------------------------------------
    # Both are named Vitinha, are Portuguese, and were born
    # in 2000. Their records must not be combined.
    # ---------------------------------------------------------

    is_vitinha = (
        (df["Player_Key"] == "vitinha")
        & (df["Nation_Key"] == "pt por")
        & (df["Born_Key"] == "2000")
    )

    psg_vitinha = (
        is_vitinha
        & (df["Squad"] == "Paris S-G")
    )

    genoa_vitinha = (
        is_vitinha
        & (df["Squad"] == "Genoa")
    )

    df.loc[psg_vitinha, "Identity_Key"] = (
        "vitor machado ferreira | pt por | 2000"
    )

    df.loc[genoa_vitinha, "Identity_Key"] = (
        "vitor manuel carvalho oliveira | pt por | 2000"
    )

    df.loc[psg_vitinha, "Player"] = "Vitinha (PSG)"
    df.loc[genoa_vitinha, "Player"] = "Vitinha (Genoa)"

    # ---------------------------------------------------------
    # 4. Identify likely transfer duplicates
    # ---------------------------------------------------------
    # This is a report for inspection.
    # Matching identity fields do not guarantee the same person.
    # ---------------------------------------------------------

    identity_summary = (
        df.groupby("Identity_Key")
        .agg(
            Occurrences=("Player", "size"),
            Unique_Squads=("Squad", "nunique"),
        )
        .reset_index()
    )

    transfer_duplicates = identity_summary[
        (identity_summary["Occurrences"] > 1)
        & (identity_summary["Unique_Squads"] > 1)
    ].copy()

    duplicate_rows = df.merge(
        transfer_duplicates,
        on="Identity_Key",
        how="inner",
    )

    duplicate_rows = duplicate_rows.sort_values(
        by=["Identity_Key", "Min"],
        ascending=[True, False],
    )

    duplicate_rows = duplicate_rows.drop(
        columns=[
            "Player_Key",
            "Nation_Key",
            "Born_Key",
        ],
        errors="ignore",
    )

    DUPLICATE_REPORT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    duplicate_rows.to_csv(
        DUPLICATE_REPORT,
        index=False,
    )

    # ---------------------------------------------------------
    # 5. Identify statistics that can be added together
    # ---------------------------------------------------------
    # These are totals across a player's records.
    # Percentages and efficiency ratios are recalculated later.
    # ---------------------------------------------------------

    total_columns = [
        "MP",
        "Starts",
        "Min",
        "90s",

        "Gls",
        "Ast",
        "G+A",
        "G-PK",
        "PK",
        "PKatt",

        "xG",
        "npxG",
        "xAG",
        "npxG+xAG",

        "Sh",
        "SoT",
        "FK",

        "Cmp",
        "Att",
        "TotDist",
        "PrgDist",
        "KP",
        "1/3",
        "PPA",
        "CrsPA",
        "PrgP",

        "SCA",
        "GCA",

        "Tkl",
        "TklW",
        "Def 3rd",
        "Mid 3rd",
        "Att 3rd",
        "Lost",

        "Blocks_stats_defense",
        "Sh_stats_defense",
        "Pass",
        "Int",
        "Tkl+Int",
        "Clr",
        "Err",

        "Touches",
        "Def Pen",
        "Def 3rd_stats_possession",
        "Mid 3rd_stats_possession",
        "Att 3rd_stats_possession",
        "Att Pen",
        "Succ",
        "Tkld",
        "Carries",
        "CPA",
        "Mis",
        "Dis",
        "Rec",
        "PrgR",

        "Fls",
        "Fld_stats_misc",
        "Crs_stats_misc",
        "Int_stats_misc",
        "TklW_stats_misc",
        "PKwon",
        "PKcon",
        "OG",
        "Recov",
        "Won",
        "Lost_stats_misc",

        "Att_stats_defense",
        "Att_stats_possession",
    ]

    # These columns are needed for recalculating rates below.
    required_rate_columns = [
        "Min", "Gls", "Ast", "PK", "G-PK",
        "Cmp", "Att", "Sh", "SoT",
        "Att_stats_defense", "Lost",
        "Att_stats_possession", "Succ",
        "Won", "Lost_stats_misc",
    ]

    missing_columns = [
        column
        for column in required_rate_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns are missing: {missing_columns}"
        )

    total_columns = [
        column
        for column in total_columns
        if column in df.columns
    ]

    # ---------------------------------------------------------
    # 6. Create one combined row per identity
    # ---------------------------------------------------------

    combined_rows = []

    for identity_key, player_group in df.groupby(
        "Identity_Key",
        sort=False,
    ):

        combined_row = {
            "Identity_Key": identity_key,
            "Player": player_group["Player"].iloc[0],
            "Nation": player_group["Nation"].iloc[0],
            "Born": player_group["Born"].iloc[0],
            "Age": player_group["Age"].iloc[0],
        }

        combined_row["Pos"] = combine_unique(
            player_group["Pos"]
        )

        combined_row["Squad"] = combine_unique(
            player_group["Squad"]
        )

        combined_row["Comp"] = combine_unique(
            player_group["Comp"]
        )

        # Add available values across the player's records.
        # If every value is missing, keep the total missing.
        for column in total_columns:
            numeric_values = pd.to_numeric(
                player_group[column],
                errors="coerce",
            )

            combined_row[column] = numeric_values.sum(
                min_count=1
            )

        combined_row["Original_Rows"] = len(player_group)

        combined_rows.append(combined_row)

    combined_df = pd.DataFrame(combined_rows)

    combined_player_count = len(combined_df)

    # ---------------------------------------------------------
    # 7. Recalculate contribution rate
    # ---------------------------------------------------------
    # G+A-PK is already a per-90 rate.
    # Do not divide this column by playing time again later.
    # ---------------------------------------------------------

    non_penalty_contributions = (
        combined_df["Gls"]
        + combined_df["Ast"]
        - combined_df["PK"]
    )

    combined_df["G+A-PK"] = (
        non_penalty_contributions
        / combined_df["Min"].replace(0, np.nan)
        * 90
    )

    # ---------------------------------------------------------
    # 8. Recalculate percentages and efficiency statistics
    # ---------------------------------------------------------
    # Calculate rates from the combined totals.
    # Replace zero denominators with NaN because those rates
    # are undefined.
    # ---------------------------------------------------------

    pass_attempts = combined_df["Att"].replace(
        0, np.nan
    )

    shots = combined_df["Sh"].replace(
        0, np.nan
    )

    shots_on_target = combined_df["SoT"].replace(
        0, np.nan
    )

    dribblers_challenged = combined_df[
        "Att_stats_defense"
    ].replace(0, np.nan)

    take_ons_attempted = combined_df[
        "Att_stats_possession"
    ].replace(0, np.nan)

    aerial_duels = (
        combined_df["Won"]
        + combined_df["Lost_stats_misc"]
    ).replace(0, np.nan)

    # Pass completion percentage.
    combined_df["Cmp%"] = (
        combined_df["Cmp"] / pass_attempts * 100
    )

    # Percentage of shots on target.
    combined_df["SoT%"] = (
        combined_df["SoT"] / shots * 100
    )

    # Non-penalty goals per shot.
    combined_df["G/Sh"] = (
        combined_df["G-PK"] / shots
    )

    # Non-penalty goals per shot on target.
    combined_df["G/SoT"] = (
        combined_df["G-PK"] / shots_on_target
    )

    # Successful challenges against dribblers.
    dribblers_tackled = (
        combined_df["Att_stats_defense"]
        - combined_df["Lost"]
    )

    combined_df["Tkl%"] = (
        dribblers_tackled / dribblers_challenged * 100
    )

    # Successful take-on percentage.
    combined_df["Succ%"] = (
        combined_df["Succ"] / take_ons_attempted * 100
    )

    # Aerial duel win percentage.
    combined_df["Won%"] = (
        combined_df["Won"] / aerial_duels * 100
    )

    # ---------------------------------------------------------
    # 9. Keep eligible outfield players
    # ---------------------------------------------------------
    # Filter AFTER combining transfers so the minutes threshold
    # uses the player's total playing time across clubs.
    # ---------------------------------------------------------

    combined_df = combined_df[
        combined_df["Pos"].notna()
        & combined_df["Pos"].str.strip().ne("")
        & ~combined_df["Pos"].str.contains(
            "GK",
            na=False,
        )
    ].copy()

    combined_df = combined_df[
        combined_df["Min"] >= MINIMUM_MINUTES
    ].copy()

    combined_df = combined_df.reset_index(drop=True)

    # ---------------------------------------------------------
    # 10. Save the cleaned dataset
    # ---------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    # ---------------------------------------------------------
    # 11. Display a summary
    # ---------------------------------------------------------

    print("Original rows:", original_row_count)

    print(
        "Likely transfer groups:",
        len(transfer_duplicates),
    )

    print(
        "Combined identities before filtering:",
        combined_player_count,
    )

    print(
        "Rows reduced by combining:",
        original_row_count - combined_player_count,
    )

    print(
        "Players removed by eligibility filters:",
        combined_player_count - len(combined_df),
    )

    print(
        "Final eligible players:",
        len(combined_df),
    )

    print()
    print(f"Cleaned dataset saved to: {OUTPUT_FILE}")
    print(f"Duplicate report saved to: {DUPLICATE_REPORT}")


if __name__ == "__main__":
    main()