# collect_multi_class_pinch_data.py
# Collects gesture data for a 6-class problem:
# 0: NO-PINCH, 1: INDEX-PINCH, 2: MIDDLE-PINCH, 3: FIST-OPEN-FAST, 4: FIST-CLOSE-FAST, 5: TWO-FINGER-SCROLL
#
# Notes:
# - We add two temporal features: fist_curl_score (0≈fist, 1≈flat) and its velocity d/dt.
# - For fast-open/fast-close, set the class to 3 or 4 and perform the gesture at speed.
# - For TWO-FINGER-SCROLL, hold index+middle extended, ring+pinky curled (thumb free).

import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import time

# ---------------- Feature helpers ----------------
def get_lm_pos(lm, i): return np.array([lm[i].x, lm[i].y, lm[i].z], np.float32)
def unit(v): n=np.linalg.norm(v); return v/n if (np.isfinite(n) and n > 1e-12) else np.zeros_like(v)

def calculate_fist_curl_score(landmarks):
    """Returns ~0 for closed fist, ~1 for fully open hand (average of 4 fingers)."""
    def get_curl(pip, tip, mcp):
        v1 = get_lm_pos(landmarks, pip) - get_lm_pos(landmarks, mcp)
        v2 = get_lm_pos(landmarks, tip) - get_lm_pos(landmarks, pip)
        v1 = unit(v1); v2 = unit(v2)
        return float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    curls = [
        (get_curl(6, 8, 5) + 1)/2.0,    # index
        (get_curl(10,12, 9) + 1)/2.0,   # middle
        (get_curl(14,16,13) + 1)/2.0,   # ring
        (get_curl(18,20,17) + 1)/2.0    # pinky
    ]
    return float(np.mean(curls))

def extract_static_features(landmarks):
    """
    Original 10 static features:
      - 2 distances (thumb-index, thumb-middle)
      - 5 finger curls (thumb..pinky in rotated frame)
      - 3 z coordinates (thumb tip z, index tip z, middle tip z)
    """
    wrist = get_lm_pos(landmarks, 0)
    p_mcp, i_mcp = get_lm_pos(landmarks, 17), get_lm_pos(landmarks, 5)

    u = unit(p_mcp - i_mcp)
    temp_v = get_lm_pos(landmarks, 9) - wrist
    n = unit(np.cross(u, temp_v))
    v = unit(np.cross(n, u))
    R = np.stack([u, v, n], axis=0)

    all_landmarks = np.array([get_lm_pos(landmarks, i) for i in range(21)])
    relative_landmarks = all_landmarks - wrist
    aligned = (R @ relative_landmarks.T).T

    thumb_tip, index_tip, middle_tip = aligned[4], aligned[8], aligned[12]
    dist_thumb_index = np.linalg.norm(thumb_tip - index_tip)
    dist_thumb_middle = np.linalg.norm(thumb_tip - middle_tip)

    def finger_curl(base, mcp, pip, tip):
        v1 = unit(aligned[pip] - aligned[mcp])
        v2 = unit(aligned[tip] - aligned[pip])
        return float(np.dot(v1, v2))

    curls = [
        finger_curl(1, 2, 3, 4),
        finger_curl(5, 6, 7, 8),
        finger_curl(9,10,11,12),
        finger_curl(13,14,15,16),
        finger_curl(17,18,19,20)
    ]
    features = np.array([dist_thumb_index, dist_thumb_middle, *curls], dtype=np.float32)
    features = np.append(features, [thumb_tip[2], index_tip[2], middle_tip[2]]).astype(np.float32)
    return features  # len = 10

# --------------------------------------------------

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
DATA_FILE = 'pinch_multi_class_data.csv'

# Check if file exists to append or write header
file_exists = os.path.isfile(DATA_FILE)

with open(DATA_FILE, 'a', newline='') as f:
    writer = csv.writer(f)
    if not file_exists:
        header = ['class']
        # 12 features: original 10 + [fist_curl_score, fist_curl_velocity]
        for i in range(12):
            header.append(f'feature_{i}')
        writer.writerow(header)

    CLASS_MAP = {
        0: "NO-PINCH",
        1: "INDEX-PINCH",
        2: "MIDDLE-PINCH",
        3: "FIST-OPEN-FAST",
        4: "FIST-CLOSE-FAST",
        5: "TWO-FINGER-SCROLL"
    }
    current_class = 0
    recording = False

    prev_curl = None
    prev_t = time.time()

    while cap.isOpened():
        success, image = cap.read()
        if not success: continue

        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        display_text = f"Class: {CLASS_MAP[current_class]}"
        color = (0, 255, 0)
        if recording:
            display_text += " (RECORDING)"
            color = (0, 0, 255)

        cv2.putText(image, display_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
        cv2.putText(image, "N: No-Pinch | I: Index-Pinch | M: Middle-Pinch", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image, "O: Fist-Open-Fast | F: Fist-Close-Fast | T: Two-Finger-Scroll", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(image, "S: Start/Stop recording | Q: Quit", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        now = time.time()
        dt = max(1e-4, now - prev_t)
        prev_t = now

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark

            curl = calculate_fist_curl_score(lm)
            curl_vel = 0.0 if prev_curl is None else (curl - prev_curl) / dt
            prev_curl = curl

            if recording:
                static_feats = extract_static_features(lm)  # 10
                feats = np.concatenate([static_feats, np.array([curl, curl_vel], dtype=np.float32)], axis=0)  # 12
                row = [current_class] + list(map(float, feats))
                writer.writerow(row)

        cv2.imshow('Multi-Class Data Collection (6-class)', image)

        key = cv2.waitKey(5) & 0xFF
        if key == ord('q'): break
        elif key == ord('n'): current_class = 0
        elif key == ord('i'): current_class = 1
        elif key == ord('m'): current_class = 2
        elif key == ord('o'): current_class = 3
        elif key == ord('f'): current_class = 4
        elif key == ord('t'): current_class = 5  # NEW: Two-Finger-Scroll
        elif key == ord('s'): recording = not recording

cap.release()
cv2.destroyAllWindows()
