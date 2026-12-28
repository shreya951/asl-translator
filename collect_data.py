import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import os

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
    # seq is a list of 20 frames, each containing 21 (x, y, z) tuples
    anchor_x, anchor_y, anchor_z = seq[0][0]  # Frame 0 wrist
    coords = []
    for frame_lms in seq:
        for x, y, z in frame_lms:
            coords.extend([x - anchor_x, y - anchor_y, z - anchor_z])
    max_val = max(map(abs, coords)) or 1.0
    return [c / max_val for c in coords]

base_options = mp_python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7
)
landmarker = vision.HandLandmarker.create_from_options(options)

DATA_DIR = "asl_data"
os.makedirs(DATA_DIR, exist_ok=True)

SIGNS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]
SEQUENCES_PER_SIGN = 30
SEQUENCE_LENGTH = 20

cap = cv2.VideoCapture(0)

for sign in SIGNS:
    while True:
        sign_data = []
        # 1. Wait for user readiness before starting the sign
        while True:
            ret, frame = cap.read()
            frame = cv2.flip(frame, 1)
            cv2.putText(frame, f"Ready for '{sign}'? Press 'S' to start ('Q' quits)", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.imshow("Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                break
            elif key == ord('q'):
                landmarker.close()
                cap.release()
                cv2.destroyAllWindows()
                exit()

        # 2. Record SEQUENCES_PER_SIGN bursts of SEQUENCE_LENGTH frames
        redo = False
        for seq_idx in range(SEQUENCES_PER_SIGN):
            # Brief 15-frame (~0.5s) countdown between clips so you can reset hand position
            for countdown in range(15, 0, -1):
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                cv2.putText(frame, f"'{sign}' Clip {seq_idx + 1}/{SEQUENCES_PER_SIGN} - Get Ready ({countdown})", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                cv2.imshow("Data Collection", frame)
                if cv2.waitKey(1) & 0xFF == ord('r'):
                    redo = True
                    break
            if redo:
                break

            window = []
            while len(window) < SEQUENCE_LENGTH:
                ret, frame = cap.read()
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                results = landmarker.detect(mp_image)

                if results.hand_landmarks:
                    hand_landmarks = results.hand_landmarks[0]
                    draw_hand(frame, hand_landmarks)
                    window.append([(lm.x, lm.y, lm.z) for lm in hand_landmarks])

                cv2.putText(frame, f"REC '{sign}' Clip {seq_idx + 1}/{SEQUENCES_PER_SIGN} [{len(window)}/{SEQUENCE_LENGTH}] | 'R' redo",
                            (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Data Collection", frame)
                if cv2.waitKey(1) & 0xFF == ord('r'):
                    redo = True
                    break

            if redo:
                break

            sign_data.append(normalize_sequence(window))

        if not redo:
            np.save(os.path.join(DATA_DIR, f"{sign}.npy"), np.array(sign_data))
            break

landmarker.close()
cap.release()
cv2.destroyAllWindows()
print("Sequence data collection complete!")
