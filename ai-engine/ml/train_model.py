
from pathlib import Path

import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dataset_loader import DatasetLoader


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "ai-engine" / "models"

MODEL_PATH = MODEL_DIR / "gesture_model.pkl"


class GestureModelTrainer:

    def __init__(self):

        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        self.loader = DatasetLoader()

    def train(self):

        print("\n===== GESTUREFLOW MODEL TRAINING =====")

        # Load dataset
        X, y = self.loader.load()

        # Check dataset
        class_counts = y.value_counts()

        if len(class_counts) < 2:
            raise ValueError(
                "At least two gesture classes are required."
            )

        if class_counts.min() < 2:
            raise ValueError(
                "Every gesture needs at least 2 samples."
            )

        print("\nSplitting dataset...")

        # Training and testing split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")

        # Train model
        print("\nTraining Random Forest model...")

        self.model.fit(X_train, y_train)

        print("Training completed!")

        # Evaluate on holdout data
        predictions = self.model.predict(X_test)

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        print("\n===== MODEL RESULTS =====")

        print(f"Accuracy: {accuracy * 100:.2f}%")

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        print("\nConfusion Matrix:")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=self.model.classes_
            )
        )

        # Save trained model
        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.model,
            MODEL_PATH
        )

        print("\n===== MODEL SAVED =====")
        print(f"Location: {MODEL_PATH}")

        return self.model


if __name__ == "__main__":

    trainer = GestureModelTrainer()

    trainer.train()
