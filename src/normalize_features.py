from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# File locations

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "prepared_features.joblib"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "models"
    / "preprocessing_bundle.joblib"
)


def main():

    # ---------------------------------------------------------
    # 1. Load the prepared data
    # ---------------------------------------------------------
    # Per-90 calculations and feature selection are already
    # complete. We do not repeat them here.
    # ---------------------------------------------------------

    prepared_data = joblib.load(INPUT_FILE)

    df = prepared_data["df"]
    feature_columns = prepared_data["feature_columns"]
    X = prepared_data["X"].copy()

    # ---------------------------------------------------------
    # 2. Check the feature matrix
    # ---------------------------------------------------------

    if X.empty:
        raise ValueError(
            "No player features are available to normalize."
        )

    # A median cannot be calculated when every value
    # in a feature is missing.
    entirely_missing_columns = X.columns[
        X.isna().all()
    ].tolist()

    if entirely_missing_columns:
        raise ValueError(
            "These features have no available values: "
            f"{entirely_missing_columns}"
        )

    # ---------------------------------------------------------
    # 3. Fill missing values with each column's median
    # ---------------------------------------------------------
    # The fitted imputer remembers the medians.
    # ---------------------------------------------------------

    imputer = SimpleImputer(
        strategy="median"
    )

    X_imputed = imputer.fit_transform(X)

    # ---------------------------------------------------------
    # 4. Standardize the feature values
    # ---------------------------------------------------------
    # This is standardization, rather than scaling to 0–1.
    #
    # standardized value = (value - mean) / standard deviation
    #
    # The fitted scaler remembers the means and scales.
    # ---------------------------------------------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X_imputed)

    # ---------------------------------------------------------
    # 5. Save the shared preprocessing bundle
    # ---------------------------------------------------------
    # All three model-training files will load this bundle.
    #
    # Save the fitted imputer and scaler so future inputs
    # can use transform() without fitting again.
    # ---------------------------------------------------------

    preprocessing_bundle = {
        "df": df,
        "feature_columns": feature_columns,
        "X_scaled": X_scaled,
        "imputer": imputer,
        "scaler": scaler,
    }

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        preprocessing_bundle,
        OUTPUT_FILE,
    )

    # ---------------------------------------------------------
    # 6. Display a summary
    # ---------------------------------------------------------

    print("Normalization completed.")

    print("\nOriginal feature shape:")
    print(X.shape)

    print("\nShape after normalization:")
    print(X_scaled.shape)

    print("\nMissing values after filling:")
    print(np.isnan(X_imputed).sum())

    print("\nFirst normalized player:")
    print(X_scaled[0])

    print("\nMinimum value in normalized data:")
    print(X_scaled.min())

    print("\nMaximum value in normalized data:")
    print(X_scaled.max())

    print(f"\nSaved to: {OUTPUT_FILE}")
    
    # Save the normalized features as a CSV
    CSV_FILE = PROJECT_ROOT / "results" / "normalized_features.csv"
    CSV_FILE.parent.mkdir(parents=True, exist_ok=True)

    normalized_df = pd.DataFrame(
        X_scaled,
        columns=feature_columns
    )

    normalized_df.to_csv(CSV_FILE, index=False)

    print(f"Saved CSV to: {CSV_FILE}")


if __name__ == "__main__":
    main()