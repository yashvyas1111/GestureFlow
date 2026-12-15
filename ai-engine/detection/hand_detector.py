import time

import cv2
import mediapipe as mp
import os
import sys

# ==========================================
# 1. IMPORT PROJECT MODULES
# ==========================================

DETECTION_DIR = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.abspath(os.path.join(DETECTION_DIR, "..", "ml"))
ACTIONS_DIR = os.path.abspath(os.path.join(DETECTION_DIR, "..", "actions"))

sys.path.append(DETECTION_DIR)
sys.path.append(ML_DIR)
sys.path.append(ACTIONS_DIR)

from finger_detector import detect_fingers
from gesture_detector import recognize_gesture
from gesture_stabilizer import GestureStabilizer
from gesture_cooldown import GestureCooldown
from feature_extractor import FeatureExtractor
from predict import GesturePredictor
from action_engine import ActionEngine


# Predictions below this confidence are treated as unknown
# so a weak guess cannot fire an action.
CONFIDENCE_THRESHOLD = 0.70

ML_GESTURES = {
    "OPEN_PALM",
    "FIST",
    "PEACE",
    "THUMBS_UP",
    "INDEX_FINGER",
    "THREE_FINGERS",
}

RULE_GESTURES = {
    "OPEN PALM",
    "FIST",
    "PEACE SIGN",
    "THUMBS UP",
}

# Mute and unmute follow the four fingers, not the trained model.
# The model was recorded on one hand and misses a different person.
FAST_GESTURES = {
    "FIST",
    "OPEN_PALM",
    "OPEN PALM",
}
FAST_CONFIRM_FRAMES = 4
FAST_LOCK_SECONDS = 0.4


def volume_pose(finger_states):
    """Fist and open palm from the four fingers. The thumb is ignored."""
    index, middle, ring, pinky = finger_states[1:]
    if (index, middle, ring, pinky) == (0, 0, 0, 0):
        return "FIST"
    if (index, middle, ring, pinky) == (1, 1, 1, 1):
        return "OPEN_PALM"
    return None


def select_gesture(predictor, extractor, hand_landmarks, finger_states):
    """Use the trained model when it exists. Otherwise use finger rules."""

    if predictor.model is None:
        return recognize_gesture(finger_states), None, "RULES"

    prediction = predictor.predict(extractor.extract(hand_landmarks))
    gesture = prediction["gesture"]
    confidence = prediction["confidence"]

    if gesture in ML_GESTURES and confidence >= CONFIDENCE_THRESHOLD:
        return gesture, confidence, "ML"

    return "UNKNOWN GESTURE", confidence, "ML"


def make_stabilizers():
    return {
        "Left": GestureStabilizer(buffer_size=5),
        "Right": GestureStabilizer(buffer_size=5),
    }


def run():

    # ==========================================
    # 2. INITIALIZE MEDIAPIPE AND THE MODEL
    # ==========================================

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    extractor = FeatureExtractor()
    predictor = GesturePredictor()
    engine = ActionEngine()
    engine.start_emergency_listener()
    recognition_mode = "ML" if predictor.model is not None else "RULES"
    valid_gestures = ML_GESTURES if recognition_mode == "ML" else RULE_GESTURES

    # ==========================================
    # 3. INITIALIZE STABILIZER AND COOLDOWN
    # ==========================================

    stabilizers = make_stabilizers()

    cooldowns = {
        "Left": GestureCooldown(cooldown_seconds=2),
        "Right": GestureCooldown(cooldown_seconds=2),
    }

    last_triggered_gestures = {
        "Left": None,
        "Right": None,
    }

    fast_repeat = {
        "Left": ("", 0),
        "Right": ("", 0),
    }
    volume_repeat = ("", 0)
    fast_lock_until = 0.0
    fast_lock_gesture = None

    # ==========================================
    # 4. INITIALIZE WEBCAM
    # ==========================================

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        hands.close()
        return

    print("GestureFlow started successfully!")
    print(f"Recognition: {recognition_mode}")
    if recognition_mode == "ML":
        print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")
    print("Controls start OFF. Press C to enable, Esc to emergency-stop, Q to quit.")

    # ==========================================
    # 5. MAIN WEBCAM LOOP
    # ==========================================

    try:

        while True:

            success, frame = cap.read()

            if not success:
                print("Could not access webcam.")
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            seen_hands = set()

            if results.multi_hand_landmarks:

                for hand_index, hand_landmarks in enumerate(
                    results.multi_hand_landmarks
                ):

                    # ==================================
                    # 6. IDENTIFY LEFT / RIGHT HAND
                    # ==================================

                    handedness = results.multi_handedness[hand_index]
                    hand_label = handedness.classification[0].label

                    if hand_label not in stabilizers:
                        continue

                    seen_hands.add(hand_label)

                    # ==================================
                    # 7. DETECT FINGERS
                    # ==================================

                    finger_states = detect_fingers(
                        hand_landmarks,
                        hand_label,
                    )

                    # ==================================
                    # 8. RECOGNIZE GESTURE
                    # ==================================

                    gesture_name, confidence, source = select_gesture(
                        predictor,
                        extractor,
                        hand_landmarks,
                        finger_states,
                    )

                    # ==================================
                    # 9. STABILIZE GESTURE
                    # ==================================

                    finger_gesture = volume_pose(finger_states)
                    if finger_gesture is not None:
                        gesture_name = finger_gesture
                        source = "FINGERS"
                        confidence = None
                        previous, count = volume_repeat
                        count = count + 1 if previous == finger_gesture else 1
                        volume_repeat = (finger_gesture, count)
                        if count >= FAST_CONFIRM_FRAMES:
                            stable_gesture = finger_gesture
                        else:
                            stable_gesture = "WAITING..."
                    else:
                        volume_repeat = ("", 0)
                        if gesture_name in FAST_GESTURES:
                            gesture_name = "UNKNOWN GESTURE"
                        stable_gesture = stabilizers[hand_label].stabilize(
                            gesture_name
                        )

                    # ==================================
                    # 10. CHECK GESTURE COOLDOWN
                    # ==================================

                    action_status = "NOT READY"

                    if stable_gesture in valid_gestures:

                        if not engine.controls_enabled:

                            action_status = "CONTROLS OFF"

                        elif last_triggered_gestures[hand_label] != stable_gesture:

                            now = time.time()
                            locked = (
                                stable_gesture in FAST_GESTURES
                                and now < fast_lock_until
                                and stable_gesture != fast_lock_gesture
                            )
                            ready = (
                                not locked
                                and (
                                    stable_gesture in FAST_GESTURES
                                    or cooldowns[hand_label].can_trigger()
                                )
                            )
                            if locked:
                                action_status = "HOLD STEADY"
                            elif ready:

                                action_status = engine.execute(stable_gesture)
                                last_triggered_gestures[hand_label] = stable_gesture
                                if stable_gesture in FAST_GESTURES:
                                    last_triggered_gestures["Left"] = stable_gesture
                                    last_triggered_gestures["Right"] = stable_gesture
                                if (
                                    stable_gesture in FAST_GESTURES
                                    and action_status == "ACTION TRIGGERED"
                                ):
                                    fast_lock_until = time.time() + FAST_LOCK_SECONDS
                                    fast_lock_gesture = stable_gesture

                                print(
                                    f"{action_status} for: {stable_gesture} | "
                                    f"{engine.last_action_message}"
                                )

                            else:

                                action_status = "COOLDOWN ACTIVE"

                        else:

                            action_status = "ALREADY TRIGGERED"

                    # ==================================
                    # 11. DRAW HAND LANDMARKS
                    # ==================================

                    mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                    )

                    height, width, channels = frame.shape

                    for index, landmark in enumerate(hand_landmarks.landmark):

                        x = int(landmark.x * width)
                        y = int(landmark.y * height)

                        cv2.putText(
                            frame,
                            str(index),
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (255, 0, 0),
                            2,
                        )

                    # ==================================
                    # 12. DISPLAY HAND INFORMATION
                    # ==================================

                    text_y = 120 + hand_index * 160

                    if confidence is None:
                        confidence_text = "n/a"
                    else:
                        confidence_text = f"{confidence:.2f}"

                    cv2.putText(
                        frame,
                        f"Hand: {hand_label} | {source}",
                        (20, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Fingers: {finger_states}",
                        (20, text_y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Gesture: {stable_gesture}",
                        (20, text_y + 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Confidence: {confidence_text}",
                        (20, text_y + 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

                    cv2.putText(
                        frame,
                        f"Action: {action_status}",
                        (20, text_y + 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0) if action_status == "ACTION TRIGGERED"
                        else (0, 165, 255),
                        2,
                    )

                    print(
                        f"Hand: {hand_label} | "
                        f"Source: {source} | "
                        f"Fingers: {finger_states} | "
                        f"Gesture: {gesture_name} | "
                        f"Confidence: {confidence_text} | "
                        f"Stable: {stable_gesture} | "
                        f"Action: {action_status}"
                    )

            # A missing hand must not keep an old gesture ready to fire.
            if not seen_hands:
                volume_repeat = ("", 0)
            for hand_label in ("Left", "Right"):
                if hand_label not in seen_hands:
                    fast_repeat[hand_label] = ("", 0)
                    if stabilizers[hand_label].gesture_history:
                        stabilizers[hand_label] = GestureStabilizer(buffer_size=5)

            controls = "ON" if engine.controls_enabled else "OFF"
            cv2.putText(
                frame,
                f"Controls: {controls}   C toggle   Esc stop   Q quit",
                (20, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0) if engine.controls_enabled else (0, 165, 255),
                2,
            )
            cv2.putText(
                frame,
                engine.last_action_message,
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            if engine.air_mouse_mode:
                cv2.putText(
                    frame,
                    "Air mouse: armed",
                    (20, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("GestureFlow - Hand Detection", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                engine.toggle_controls()
                print(engine.last_action_message)
            if key == 27:
                engine.emergency_stop()
                print(engine.last_action_message)

    finally:

        engine.stop_emergency_listener()
        cap.release()
        cv2.destroyAllWindows()
        hands.close()

        print("GestureFlow stopped successfully.")


if __name__ == "__main__":
    run()
