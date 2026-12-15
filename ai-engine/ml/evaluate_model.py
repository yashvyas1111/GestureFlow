
from pathlib import Path

import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt

from dataset_loader import DatasetLoader


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "ai-engine"
    / "models"
    / "gesture_model.pkl"
)

REPORT_DIR = PROJECT_ROOT / "ai-engine" / "reports"


class GestureModelEvaluator:

    def __init__(self):

        self.loader = DatasetLoader()
        self.model = None

    def load_model(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model not found. "
                "Run train_model.py first."
            )

        self.model = joblib.load(MODEL_PATH)

        print("Model loaded successfully!")

    def evaluate(self):

        print("\n===== GESTUREFLOW MODEL EVALUATION =====")

        # Load dataset
        X, y = self.loader.load()

        # Load trained model
        self.load_model()

        # Recreate the same holdout split
        _, X_test, _, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        # Predict gestures
        predictions = self.model.predict(X_test)

        # Calculate accuracy
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        print("\n===== EVALUATION RESULTS =====")

        print(f"Accuracy: {accuracy * 100:.2f}%")

        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        # Confusion matrix
        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=self.model.classes_
        )

        print("\nConfusion Matrix:")
        print(matrix)

        # Save confusion matrix image
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=self.model.classes_
        )

        display.plot(
            cmap="Purples",
            xticks_rotation=45
        )

        plt.title("GestureFlow - Confusion Matrix")
        plt.tight_layout()

        image_path = REPORT_DIR / "confusion_matrix.png"

        plt.savefig(
            image_path,
            dpi=150
        )

        plt.close()

        print("\nEvaluation report saved:")
        print(image_path)


if __name__ == "__main__":

    evaluator = GestureModelEvaluator()

    evaluator.evaluate()
