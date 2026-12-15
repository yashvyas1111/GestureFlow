
from collections import deque


class GestureStabilizer:

    def __init__(self, buffer_size=5):
        self.buffer_size = buffer_size
        self.gesture_history = deque(maxlen=buffer_size)

    def stabilize(self, gesture_name):

        # Ignore unknown gestures
        if gesture_name == "UNKNOWN GESTURE":
            return "UNKNOWN GESTURE"

        # Store valid gesture
        self.gesture_history.append(gesture_name)

        # Wait until history is full
        if len(self.gesture_history) < self.buffer_size:
            return "WAITING..."

        # Find most common gesture
        most_common_gesture = max(
            set(self.gesture_history),
            key=self.gesture_history.count
        )

        # Confirm stable gesture
        if self.gesture_history.count(most_common_gesture) >= 4:
            return most_common_gesture

        return "UNSTABLE"
