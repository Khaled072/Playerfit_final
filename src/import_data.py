from pathlib import Path

import kagglehub
from kagglehub import KaggleDatasetAdapter


DATASET_NAME = "hubertsidorowicz/football-players-stats-2024-2025"

DATA_FILES = [
    "players_data-2024_2025.csv",
    "players_data_light-2024_2025.csv",
]


def main():
    data_folder = Path("data")
    data_folder.mkdir(exist_ok=True)

    for file_name in DATA_FILES:
        print(f"Loading {file_name}...")

        df = kagglehub.load_dataset(
            KaggleDatasetAdapter.PANDAS,
            DATASET_NAME,
            file_name,
        )
       

        output_path = data_folder / file_name
        df.to_csv(output_path, index=False)

        print(f"Saved to: {output_path}")
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")
        print()


if __name__ == "__main__":
    main()