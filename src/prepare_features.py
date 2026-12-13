from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ---------------------------------------------------------
# File locations
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "players_combined_corrected.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "prepared_features.joblib"
)


def main():

    # ---------------------------------------------------------
    # 1. Load the cleaned dataset
    # ---------------------------------------------------------
    # Transfers are already combined.
    # Goalkeepers are already removed.
    # Players already have at least 900 combined minutes.
    # ---------------------------------------------------------

    df = pd.read_csv(INPUT_FILE)

    df = df.reset_index(drop=True)

    # ---------------------------------------------------------
    # 2. Calculate per-90 statistics
    # ---------------------------------------------------------
    # Per-90 value = total / minutes played * 90
    # ---------------------------------------------------------

    per_90_columns = [
        "Gls",
        "Ast",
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

    minutes = pd.to_numeric(
        df["Min"],
        errors="coerce",
    )

    if minutes.isna().any() or (minutes <= 0).any():
        raise ValueError(
            "Every player must have valid, positive minutes."
        )

    for column in per_90_columns:
        total_values = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        df[f"{column}_per90"] = (
            total_values / minutes * 90
        )

    # G+A-PK is already per 90 from clean_data.py.
    # Copy it without dividing again.
    df["G+A-PK_per90"] = pd.to_numeric(
        df["G+A-PK"],
        errors="coerce",
    )

    # ---------------------------------------------------------
    # 3. Select the features used by all three models
    # ---------------------------------------------------------
    # Age is excluded.
    # Names, positions, and squads remain in df for display
    # and evaluation, but are not model inputs.
    # ---------------------------------------------------------

    feature_columns = [
        # Attacking
        "Gls_per90",
        "Ast_per90",
        "G+A-PK_per90",
        "xG_per90",
        "xAG_per90",
        "Sh_per90",
        "SoT_per90",

        # Passing and progression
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

    # Check that all expected features exist.
    # This prevents models from silently using fewer features.
    missing_columns = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    X = df[feature_columns].copy()

    # Convert invalid numerical entries to missing values.
    X = X.apply(
        pd.to_numeric,
        errors="coerce",
    )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # ---------------------------------------------------------
    # 4. Save the prepared data
    # ---------------------------------------------------------
    # Save player information and model features together
    # so their rows remain aligned.
    # ---------------------------------------------------------

    prepared_data = {
        "df": df,
        "feature_columns": feature_columns,
        "X": X,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        prepared_data,
        OUTPUT_FILE,
    )

    # ---------------------------------------------------------
    # 5. Display a summary
    # ---------------------------------------------------------

    print("Feature preparation completed.")
    print("Players:", len(df))
    print("Features:", len(feature_columns))

    print("\nFeatures being used:")
    for column in feature_columns:
        print(column)

    print("\nMissing values in selected features:")
    print(X.isna().sum())

    print("\nPosition distribution:")
    print(df["Pos"].value_counts())

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()