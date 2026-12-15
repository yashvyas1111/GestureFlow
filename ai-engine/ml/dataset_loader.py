
import pandas as pd
from pathlib import Path


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset location
DATASET_PATH = PROJECT_ROOT / "dataset" / "gestures.csv"


class DatasetLoader:

    def __init__(self, dataset_path=DATASET_PATH):
        self.dataset_path = Path(dataset_path)

        self.feature_columns = [
            f"feature_{i}" for i in range(63)
        ]

    def load(self):

        if not self.dataset_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_path}"
            )

        # Read CSV
        df = pd.read_csv(self.dataset_path)

        if df.empty:
            raise ValueError("Dataset is empty.")

        # Validate required columns
        required_columns = ["label", "hand"] + self.feature_columns

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Remove incomplete rows
        df = df.dropna(
            subset=["label"] + self.feature_columns
        )

        if df.empty:
            raise ValueError("No valid samples found.")

        # Input features
        X = df[self.feature_columns].astype("float32")

        # Target labels
        y = df["label"].astype(str)

        # Dataset information
        print("\n===== GESTUREFLOW DATASET =====")
        print(f"Total samples: {len(df)}")
        print(f"Total features: {len(self.feature_columns)}")
        print(f"Gesture classes: {y.nunique()}")

        print("\nSamples per gesture:")
        print(y.value_counts())

        return X, y


if __name__ == "__main__":

    loader = DatasetLoader()

    X, y = loader.load()

    print("\nDataset loaded successfully!")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
