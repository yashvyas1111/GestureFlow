
import numpy as np


class FeatureExtractor:
    """
    Extracts normalized features from MediaPipe hand landmarks.
    """

    def __init__(self):
        self.landmark_count = 21
        self.feature_count = 63

    def extract(self, hand_landmarks):

        if hand_landmarks is None:
            return None

        landmarks = hand_landmarks.landmark

        if len(landmarks) != self.landmark_count:
            raise ValueError(
                f"Expected 21 landmarks, received {len(landmarks)}"
            )

        points = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32
        )

        if not np.isfinite(points).all():
            return None

        wrist = points[0].copy()
        points = points - wrist

        scale = np.linalg.norm(points, axis=1).max()

        if scale < 1e-6:
            return None

        points = points / scale

        return points.flatten()
