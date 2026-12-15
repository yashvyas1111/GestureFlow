
def recognize_gesture(finger_states):

    gestures = {
        (1, 1, 1, 1, 1): "OPEN PALM",
        (0, 0, 0, 0, 0): "FIST",
        (0, 1, 1, 0, 0): "PEACE SIGN",
        (1, 0, 0, 0, 0): "THUMBS UP"
    }

    return gestures.get(tuple(finger_states), "UNKNOWN GESTURE")
