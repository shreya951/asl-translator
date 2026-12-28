import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
from collections import deque


model_data = np.load("asl_model.npz")
W1, b1 = model_data["W1"], model_data["b1"]
W2, b2 = model_data["W2"], model_data["b2"]
classes = model_data["classes"]

def predict_probs(features):
    h = np.maximum(0, features @ W1 + b1)
    logits = h @ W2 + b2
    exp_z = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return (exp_z / np.sum(exp_z, axis=1, keepdims=True))[0]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

def draw_hand(frame, landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (255, 255, 255), 2)
    for pt in points:
        cv2.circle(frame, pt, 4, (0, 0, 255), -1)

def normalize_sequence(seq):
    anchor_x, anchor_y, anchor_z = seq[0][0]
    coords = []
    for frame_lms in seq:
        for x, y, z in frame_lms:
            coords.extend([x - anchor_x, y - anchor_y, z - anchor_z])
    max_val = max(map(abs, coords)) or 1.0
    return np.array([c / max_val for c in coords]).reshape(1, -1)

base_options = mp_python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7
)
landmarker = vision.HandLandmarker.create_from_options(options)

SEQUENCE_LENGTH = 20
frame_buffer = deque(maxlen=SEQUENCE_LENGTH)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    results = landmarker.detect(mp_image)

    if results.hand_landmarks:
        hand_landmarks = results.hand_landmarks[0]
        draw_hand(frame, hand_landmarks)
        frame_buffer.append([(lm.x, lm.y, lm.z) for lm in hand_landmarks])

        if len(frame_buffer) == SEQUENCE_LENGTH:
            features = normalize_sequence(frame_buffer)
            probs = predict_probs(features)
            max_prob = np.max(probs)
            predicted_sign = classes[np.argmax(probs)]
            if max_prob > 0.70:
                cv2.putText(frame, f"Sign: {predicted_sign} ({max_prob*100:.0f}%)", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
    else:
        # Clear buffer when hand leaves frame so old motion doesn't carry over
        frame_buffer.clear()

    cv2.imshow("Live ASL Sequence Translator", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

landmarker.close()
cap.release()
cv2.destroyAllWindows()
