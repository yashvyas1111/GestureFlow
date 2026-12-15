
import csv
import cv2
import mediapipe as mp
from pathlib import Path

from feature_extractor import FeatureExtractor


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
CSV_FILE = DATASET_DIR / "gestures.csv"

DATASET_DIR.mkdir(parents=True, exist_ok=True)


# Gesture labels and keyboard controls
GESTURES = {
    ord("1"): "OPEN_PALM",
    ord("2"): "FIST",
    ord("3"): "PEACE",
    ord("4"): "THUMBS_UP",
    ord("5"): "INDEX_FINGER",
    ord("6"): "THREE_FINGERS",
}


class GestureDataCollector:

    def __init__(self):
        self.extractor = FeatureExtractor()

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        self.current_gesture = None
        self.total_samples = 0

        self.csv_file = open(
            CSV_FILE,
            "a",
            newline="",
            encoding="utf-8"
        )

        self.writer = csv.writer(self.csv_file)

        if CSV_FILE.stat().st_size == 0:
            self.writer.writerow(
                ["label", "hand"] +
                [f"feature_{i}" for i in range(63)]
            )
            self.csv_file.flush()

    def collect_sample(self, landmarks, hand_label):

        features = self.extractor.extract(landmarks)

        if features is None:
            return False

        row = [
            self.current_gesture,
            hand_label
        ] + features.tolist()

        self.writer.writerow(row)
        self.csv_file.flush()

        self.total_samples += 1

        return True

    def run(self):

        camera = cv2.VideoCapture(0)

        if not camera.isOpened():
            print("ERROR: Could not open webcam.")
            self.close()
            return

        print("\n===== GESTUREFLOW DATA COLLECTOR =====")
        print("Select a gesture using keys 1-6.")
        print("Press SPACE to collect a sample.")
        print("Press Q to quit.")
        print(f"Dataset: {CSV_FILE}")

        try:
            while camera.isOpened():

                success, frame = camera.read()

                if not success:
                    print("ERROR: Camera frame unavailable.")
                    break

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = self.hands.process(rgb_frame)

                hand_landmarks = None
                hand_label = "Unknown"

                if results.multi_hand_landmarks:

                    hand_landmarks = results.multi_hand_landmarks[0]

                    if results.multi_handedness:
                        hand_label = (
                            results.multi_handedness[0]
                            .classification[0].label
                        )

                    self.mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS
                    )

                # Display selected gesture
                cv2.putText(
                    frame,
                    f"Gesture: {self.current_gesture or 'Not Selected'}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Samples: {self.total_samples}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "1-6: Select Gesture | SPACE: Capture | Q: Quit",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1
                )

                cv2.imshow("GestureFlow Data Collector", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                elif key in GESTURES:
                    self.current_gesture = GESTURES[key]
                    print(
                        f"\nSelected gesture: {self.current_gesture}"
                    )

                elif key == ord(" "):

                    if self.current_gesture is None:
                        print("Select a gesture first!")
                        continue

                    if hand_landmarks is None:
                        print("No hand detected. Try again.")
                        continue

                    if self.collect_sample(
                        hand_landmarks,
                        hand_label
                    ):
                        print(
                            f"Saved {self.current_gesture} "
                            f"| Total: {self.total_samples}"
                        )

        finally:
            camera.release()
            cv2.destroyAllWindows()
            self.close()

    def close(self):
        if hasattr(self, "hands"):
            self.hands.close()

        if hasattr(self, "csv_file") and not self.csv_file.closed:
            self.csv_file.close()


if __name__ == "__main__":
    collector = GestureDataCollector()
    collector.run()
