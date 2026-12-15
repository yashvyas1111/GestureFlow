def detect_fingers(hand_landmarks, hand_label):

    fingers = []
    landmarks = hand_landmarks.landmark

    # Thumb detection
    thumb_tip = landmarks[4]
    thumb_joint = landmarks[3]

    if hand_label == "Right":
        fingers.append(1 if thumb_tip.x < thumb_joint.x else 0)
    else:
        fingers.append(1 if thumb_tip.x > thumb_joint.x else 0)

    # Other four fingers
    finger_tips = [8, 12, 16, 20]
    finger_joints = [6, 10, 14, 18]

    for tip, joint in zip(finger_tips, finger_joints):
        if landmarks[tip].y < landmarks[joint].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers