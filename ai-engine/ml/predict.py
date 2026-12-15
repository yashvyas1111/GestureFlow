
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "ai-engine"
    / "models"
    / "gesture_model.pkl"
)


class GesturePredictor:

    def __init__(self):

        self.model = None
        self.load_model()

    def load_model(self):

        if not MODEL_PATH.exists():

            print("WARNING: Trained model not found.")

            self.model = None
            return

        self.model = joblib.load(MODEL_PATH)

        print("GestureFlow ML model loaded successfully!")

    def predict(self, features):

        if self.model is None:
            return {
                "gesture": "MODEL_NOT_TRAINED",
                "confidence": 0.0
            }

        if features is None:
            return {
                "gesture": "UNKNOWN",
                "confidence": 0.0
            }

        features = np.asarray(
            features,
            dtype=np.float32
        ).reshape(1, -1)

        if features.shape[1] != 63:
            raise ValueError(
                f"Expected 63 features, got {features.shape[1]}"
            )

        # Keep the column names used during training.
        names = getattr(self.model, "feature_names_in_", None)
        if names is not None:
            model_input = pd.DataFrame(features, columns=list(names))
        else:
            model_input = features

        # Predict probabilities
        probabilities = self.model.predict_proba(model_input)[0]

        # Get highest probability
        best_index = int(np.argmax(probabilities))

        gesture = str(
            self.model.classes_[best_index]
        )

        confidence = float(
            probabilities[best_index]
        )

        return {
            "gesture": gesture,
            "confidence": confidence
        }
