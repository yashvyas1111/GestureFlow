
import os
import sys

sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "ai-engine",
        "detection"
    )
)

from gesture_stabilizer import GestureStabilizer

stabilizer = GestureStabilizer()

gestures = [
    "OPEN PALM",
    "OPEN PALM",
    "UNKNOWN",
    "OPEN PALM",
    "OPEN PALM",
    "OPEN PALM"
]

for gesture in gestures:
    result = stabilizer.stabilize(gesture)
    print("Input:", gesture, "| Stable:", result)
