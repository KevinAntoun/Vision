# vision.py
# Multi-class SVM (No-Pinch, Index-Pinch, Middle-Pinch, Fist-Open-Fast, Fist-Close-Fast, Two-Finger-Scroll)
# - Classification on RAW landmarks (snappy)
# - Kalman + OneEuro for cursor motion (smooth)
# - Learned gestures: Win+Tab (open-fast) / Win+D (close-fast)
# - SVM-driven two-finger displacement-based continuous scroll (class 5)
# - Middle pinch: identical drag behavior to index pinch (tap=right click, hold=right-button drag)
# - Handedness mirroring so a left-hand–trained SVM works with either hand

import cv2
import time
import math
import threading
import numpy as np
import pyautogui
import pickle
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2 as mp_landmark
import platform

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0

IS_WINDOWS = (platform.system().lower() == 'windows')

# ================= One-Euro Filter =================
class OneEuro:
    def __init__(self, freq=120.0, min_cutoff=1.5, beta=0.03, dcutoff=1.0):
        self.freq=freq; self.min_cutoff=min_cutoff; self.beta=beta; self.dcutoff=dcutoff
        self.xp=None; self.dxp=None; self.tp=None
    def _alpha(self, cutoff):
        tau = 1.0/(2*math.pi*cutoff); te = 1.0/max(1e-6, self.freq)
        return 1.0/(1.0+tau/te)
    def __call__(self, x, t=None):
        if self.tp is None:
            self.tp=time.time() if t is None else t
            self.xp=np.array(x, np.float32); self.dxp=np.zeros_like(self.xp)
            return self.xp.copy()
        tn=time.time() if t is None else t
        dt=max(1e-6, tn-self.tp); self.freq=1.0/dt; self.tp=tn
        x=np.array(x, np.float32); dx=(x-self.xp)*self.freq
        a_d=self._alpha(self.dcutoff); dxh=a_d*dx+(1-a_d)*self.dxp
        cutoff=self.min_cutoff+self.beta*float(np.linalg.norm(dxh))
        a=self._alpha(cutoff); xh=a*x+(1-a)*self.xp
        self.xp=xh; self.dxp=dxh
        return xh.copy()

# ================= Kalman Filter for Landmark Smoothing =================
class KalmanFilter3D:
    def __init__(self, dt=1/60.0, process_noise=1e-4, measurement_noise=1e-2):
        self.kalman = cv2.KalmanFilter(6, 3)
        self.kalman.transitionMatrix = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ], dtype=np.float32)
        self.kalman.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ], dtype=np.float32)
        self.kalman.processNoiseCov = np.eye(6, dtype=np.float32) * process_noise
        self.kalman.measurementNoiseCov = np.eye(3, dtype=np.float32) * measurement_noise
        self.kalman.errorCovPost = np.eye(6, dtype=np.float32) * 1

    def predict(self): return self.kalman.predict()
    def correct(self, measurement): return self.kalman.correct(measurement)

# ================= Threaded Camera =================
class CamThread:
    def __init__(self, index=0, w=960, h=540):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)   # correct constant
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.lock = threading.Lock(); self.frame = None; self.alive = True
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start()
    def _loop(self):
        while self.alive:
            ok, f = self.cap.read()
            if not ok: time.sleep(0.002); continue
            f = cv2.flip(f, 1)
            with self.lock: self.frame = f
    def read(self):
        with self.lock: return None if self.frame is None else self.frame.copy()
    def release(self):
        self.alive = False; time.sleep(0.02); self.cap.release()

# ================= Tunables & State =================
CAM_INDEX=0; CAM_W, CAM_H=960,540; MODEL_COMPLEXITY=1
MOTION_GAIN = 8800.0; MAX_SPEED = 3200.0; PRECISION_GAIN = 0.40; BALLISTIC_GAMMA = 1.05
pos_filt = OneEuro(min_cutoff=0.85, beta=0.03)
vel_filt = OneEuro(min_cutoff=2.5, beta=0.015)
MAX_JERK = 4500.0; prev_vx, prev_vy, frac_dx, frac_dy = 0.0, 0.0, 0.0, 0.0

# Tap/hold tuning (tap vs drag identical for index & middle)
PINCH_DEBOUNCE_S = 0.03
PINCH_MIN_TAP = 0.06
PINCH_MAX_TAP_MOVE = 20
HOLD_LEFT_DRAG = 0.12
HOLD_RIGHT_DRAG = HOLD_LEFT_DRAG
PINCH_CONFIRM_N = 2
HUD=True

# --- SVM-driven Two-finger displacement-based Scroll (class 5) ---
SCROLL_CLASS = 5
TF_CONFIRM_FRAMES = 1
TF_RELEASE_FRAMES = 1

# Deadzone around anchor (pixels in raw display space)
SCROLL_DZ_PX = 12.0

# New resolution-aware + S-curve speed mapping
SCROLL_NORM_FRAC = 0.20   # fraction of min(screen_w,screen_h) where you hit ~80% of max speed
SCROLL_MIN_TPS_V = 30.0   # minimal vertical ticks/sec once outside deadzone
SCROLL_MIN_TPS_H = 20.0   # minimal horizontal ticks/sec once outside deadzone
SCROLL_MAX_TPS_V = 1200.0  # cap vertical speed in ticks/sec
SCROLL_MAX_TPS_H = 700.0  # cap horizontal speed in ticks/sec
SCROLL_SHAPE_K  = 3.0     # S-curve steepness (bigger = faster ramp)
SCROLL_GAMMA    = 1.08    # small extra shaping for precision near neutral

# Optional time-based acceleration while the gesture is held
SCROLL_ACCEL_TAU_S   = 0.45   # time constant (s) to ramp acceleration
SCROLL_ACCEL_MULT_MAX = 1.8   # max extra multiplier at long holds

# Anchor follow (prevents running out of room)
SCROLL_ANCHOR_FOLLOW_PER_S = 0.25

HSCROLL_ENABLE = True
SCROLL_INVERT_Y = False
SCROLL_INVERT_X = False

# Gesture debounce/cooldown for learned classes
GESTURE_COOLDOWN = 1.0
GESTURE_CONFIRM_FRAMES = 2

# ---- Handedness support ----
TRAINED_HAND = 'Left'  # your SVM was trained on LEFT hand

mp_hands=mp.solutions.hands
hands=mp_hands.Hands(False, 1, MODEL_COMPLEXITY, 0.5, 0.5)  # max_num_hands=1
cam=CamThread(CAM_INDEX, CAM_W, CAM_H); screen_w, screen_h = pyautogui.size()
last_t=time.time(); neutral_centroid=None; calibrating=True; CAL_FR=25; cal_buf=[]
prev_centroid=None; left_drag=False; right_drag=False
tf_scroll=False
snapshot_msg_timer = 0.0

# --- States ---
pinch_state = 0
last_pinch_state = 0
t_pinch_start = 0.0
move_accum = 0.0
last_state_change_time = 0.0
pinch_confirm_counter = 0

task_view_active = False
last_gesture_time = 0.0
open_frames = 0
close_frames = 0

# Two-finger scroll state
tf_confirm = 0
tf_release = 0
idx_anchor_xy = None
tf_v_acc = 0.0
tf_h_acc = 0.0
idx_xy_filter = OneEuro(min_cutoff=3.0, beta=0.02)  # smooth fingertip pixels
tf_hold_time = 0.0  # seconds the 2F gesture has been held (for acceleration)

# --- Model Loading ---
try:
    with open('pinch_multi_class_svm.pkl', 'rb') as f: svm_model = pickle.load(f)
    with open('pinch_multi_class_scaler.pkl', 'rb') as f: scaler = pickle.load(f)
    print("Successfully loaded multi-class SVM model and scaler.")
except FileNotFoundError:
    print("\n\n!!! Model/scaler not found! Run the training script first. !!!\n\n")
    svm_model, scaler = None, None
except Exception as e:
    print(f"Error loading model: {e}"); svm_model, scaler = None, None

# ---------------- Helpers ----------------
def get_lm_pos(lm, i): return np.array([lm[i].x, lm[i].y, lm[i].z], np.float32)
def unit(v): n=np.linalg.norm(v); return v/n if (np.isfinite(n) and n > 1e-12) else np.zeros_like(v)

def mirror_landmarks_x(lms):
    """Return a new list of NormalizedLandmark with x mirrored (for handedness)."""
    mirrored = []
    for p in lms:
        q = mp_landmark.NormalizedLandmark()
        q.x = 1.0 - float(p.x)
        q.y = float(p.y)
        q.z = float(p.z)
        mirrored.append(q)
    return mirrored

def calculate_fist_curl_score(landmarks):
    def get_curl(pip, tip, mcp):
        v1 = get_lm_pos(landmarks, pip) - get_lm_pos(landmarks, mcp)
        v2 = get_lm_pos(landmarks, tip) - get_lm_pos(landmarks, pip)
        v1 = unit(v1); v2 = unit(v2)
        return float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    curls = [
        (get_curl(6, 8, 5) + 1)/2.0,
        (get_curl(10,12, 9) + 1)/2.0,
        (get_curl(14,16,13) + 1)/2.0,
        (get_curl(18,20,17) + 1)/2.0
    ]
    return float(np.mean(curls))

def extract_static_features(landmarks):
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
    return features  # 10

def build_model_features(landmarks, prev_curl, dt):
    static_feats = extract_static_features(landmarks)  # 10
    curl = calculate_fist_curl_score(landmarks)
    curl_vel = 0.0 if prev_curl is None else (curl - prev_curl) / max(1e-4, dt)
    feats = np.concatenate([static_feats, np.array([curl, curl_vel], dtype=np.float32)], axis=0)  # 12
    return feats, curl

# ================= Main =================
mp_drawing = mp.solutions.drawing_utils; mp_styles = mp.solutions.drawing_styles
kalman_filters = [KalmanFilter3D() for _ in range(21)]
print("Air Trackpad: Multi-Class ML Build (6-class with SVM scroll)")
print("Keys: R=Recalibrate C=Center Q=quit")

prev_curl_for_rt = None
last_t = time.time()

# Helper: S-curve mapping from displacement (px) to ticks/sec
def _scroll_speed_tps(displacement_px, norm_px, tps_min, tps_max):
    """
    displacement_px: signed px from anchor (after deadzone/shaping)
    norm_px: pixels that represent ~80% of max speed (resolution-aware)
    returns signed ticks/sec
    """
    if displacement_px == 0.0: return 0.0
    sign = 1.0 if displacement_px > 0 else -1.0
    # Normalize and apply gentle gamma for precision near zero
    x = min(3.0, max(0.0, (abs(displacement_px) / max(1e-6, norm_px)) ** SCROLL_GAMMA))
    # Smooth S-curve ramp, saturates to 1.0
    s = math.tanh(SCROLL_SHAPE_K * x)
    # Map to [tps_min, tps_max]
    speed = tps_min + (tps_max - tps_min) * s
    return sign * speed

while True:
    frame = cam.read()
    if frame is None: time.sleep(0.005); continue
    now = time.time(); dt = now - last_t; last_t = now
    if not np.isfinite(dt) or dt < 1e-4: dt = 1.e-3
    if dt > 0.05: dt = 0.05  # also stabilizes smoothing

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB); res = hands.process(rgb)
    h, w = frame.shape[:2]

    if res.multi_hand_landmarks:
        try:
            # ---------------- Handedness + landmark views ----------------
            handed_label = None
            if hasattr(res, "multi_handedness") and len(res.multi_handedness) > 0:
                handed_label = res.multi_handedness[0].classification[0].label  # 'Left' or 'Right'

            # RAW landmarks for cursor smoothing (un-mirrored to keep motion natural)
            lm_raw = res.multi_hand_landmarks[0].landmark

            # Landmarks for model (mirror if detected hand != training hand)
            if handed_label is not None and handed_label != TRAINED_HAND:
                lm_for_model = mirror_landmarks_x(lm_raw)
            else:
                lm_for_model = [p for p in lm_raw]

            # --- SMOOTH landmarks (for motion/drawing) ---
            lm_sm = []
            for i, pl in enumerate(lm_raw):
                kalman_filters[i].predict()
                meas = np.array([[pl.x],[pl.y],[pl.z]], dtype=np.float32)
                corrected = kalman_filters[i].correct(meas)
                nl = mp_landmark.NormalizedLandmark()
                nl.x, nl.y, nl.z = float(corrected[0,0]), float(corrected[1,0]), float(corrected[2,0])
                lm_sm.append(nl)

            # --- Build features and predict ---
            predicted_class = 0
            if svm_model and scaler:
                feats, cur_curl = build_model_features(lm_for_model, prev_curl_for_rt, dt)
                prev_curl_for_rt = cur_curl
                scaled = scaler.transform([feats])
                predicted_class = int(svm_model.predict(scaled)[0])
            else:
                prev_curl_for_rt = calculate_fist_curl_score(lm_for_model)

            # --- SVM-driven scroll gating (class 5) when NOT pinching ---
            if pinch_state == 0:
                if predicted_class == SCROLL_CLASS:
                    tf_confirm = min(TF_CONFIRM_FRAMES, tf_confirm + 1)
                    tf_release = 0
                else:
                    tf_release = min(TF_RELEASE_FRAMES, tf_release + 1)
                    tf_confirm = 0

                if not tf_scroll and tf_confirm >= TF_CONFIRM_FRAMES:
                    tf_scroll = True
                    # set anchor to current index tip in pixels (smoothed)
                    idx_tip = lm_sm[8]
                    idx_px = np.array([idx_tip.x * w, idx_tip.y * h], np.float32)
                    idx_px_sm = idx_xy_filter(idx_px, t=now)
                    idx_anchor_xy = idx_px_sm.copy()
                    tf_v_acc = 0.0; tf_h_acc = 0.0
                    tf_hold_time = 0.0
                elif tf_scroll and tf_release >= TF_RELEASE_FRAMES:
                    tf_scroll = False
                    idx_anchor_xy = None
                    tf_v_acc = 0.0; tf_h_acc = 0.0
                    tf_hold_time = 0.0
            else:
                if tf_scroll:
                    tf_scroll = False
                    idx_anchor_xy = None
                    tf_v_acc = 0.0; tf_h_acc = 0.0
                    tf_hold_time = 0.0
                tf_confirm = 0; tf_release = 0

            # --- Pinch state machine (index / middle) ---
            ready_for_change = (now - last_state_change_time) > PINCH_DEBOUNCE_S

            if predicted_class in (0,1,2):
                if pinch_state == 0 and predicted_class in (1,2):
                    if ready_for_change:
                        pinch_confirm_counter = pinch_confirm_counter + 1 if last_pinch_state == predicted_class else 1
                        last_pinch_state = predicted_class
                        if pinch_confirm_counter >= PINCH_CONFIRM_N:
                            pinch_state = predicted_class
                            last_state_change_time = now
                            t_pinch_start = now
                            move_accum = 0.0
                            if left_drag: pyautogui.mouseUp(); left_drag = False
                            if right_drag: pyautogui.mouseUp(button='right'); right_drag = False
                            pinch_confirm_counter = 0
                elif predicted_class != pinch_state and ready_for_change:
                    last_state_change_time = now
                    prev_state = pinch_state
                    pinch_state = predicted_class

                    if prev_state == 1:
                        if left_drag:
                            pyautogui.mouseUp(); left_drag = False
                        elif (now - t_pinch_start) > PINCH_MIN_TAP and move_accum < PINCH_MAX_TAP_MOVE:
                            pyautogui.click()
                    elif prev_state == 2:
                        if right_drag:
                            pyautogui.mouseUp(button='right'); right_drag = False
                        else:
                            if (now - t_pinch_start) > PINCH_MIN_TAP and move_accum < PINCH_MAX_TAP_MOVE:
                                pyautogui.click(button='right')

                    pinch_confirm_counter = 0
                else:
                    if pinch_state != 0:
                        pinch_confirm_counter = 0

            # Learned fist gestures (classes 3 & 4) disabled while scrolling
            if (now - last_gesture_time) > GESTURE_COOLDOWN and pinch_state == 0 and not tf_scroll:
                if predicted_class == 3:
                    open_frames += 1; close_frames = 0
                elif predicted_class == 4:
                    close_frames += 1; open_frames = 0
                else:
                    open_frames = 0; close_frames = 0

                if open_frames >= GESTURE_CONFIRM_FRAMES and IS_WINDOWS:
                    if task_view_active: pyautogui.press('esc')
                    else: pyautogui.hotkey('win', 'tab')
                    task_view_active = not task_view_active
                    last_gesture_time = now; open_frames = 0
                elif close_frames >= GESTURE_CONFIRM_FRAMES and IS_WINDOWS:
                    pyautogui.hotkey('win', 'd')
                    task_view_active = False
                    last_gesture_time = now; close_frames = 0
            else:
                if pinch_state != 0 or (now - last_gesture_time) <= GESTURE_COOLDOWN:
                    open_frames = 0; close_frames = 0

            # --- Continuous actions (drag holds) ---
            if pinch_state == 1 and not left_drag and (now - t_pinch_start) > HOLD_LEFT_DRAG:
                pyautogui.mouseDown(); left_drag = True
            elif pinch_state == 2 and not right_drag and (now - t_pinch_start) > HOLD_RIGHT_DRAG:
                pyautogui.mouseDown(button='right'); right_drag = True

            # --- Cursor Motion (use SMOOTH landmarks) ---
            all_nodes = np.array([[l.x, l.y] for l in lm_sm], np.float32)
            wts = np.array([
                1.6, 1.3, 1.15, 1.0, 0.6,
                1.3, 1.15, 0.95, 0.6,
                1.3, 1.15, 0.95, 0.6,
                1.25,1.1, 0.92, 0.58,
                1.2, 1.05, 0.9, 0.55
            ], dtype=np.float32)
            wts /= (np.sum(wts) + 1e-9)
            centroid = (all_nodes * wts[:, None]).sum(axis=0)

            if calibrating:
                cal_buf.append(centroid.copy())
                if len(cal_buf) >= CAL_FR:
                    neutral_centroid = np.mean(np.stack(cal_buf,0),0).astype(np.float32)
                    cal_buf.clear(); calibrating=False
                    prev_centroid=None; frac_dx=frac_dy=0.0; prev_vx=prev_vy=0.0
            else:
                pos_rel = centroid - (neutral_centroid if neutral_centroid is not None else centroid)
                pos_sm = pos_filt(pos_rel, t=now)
                if prev_centroid is None: prev_centroid = pos_sm.copy()
                d_pos = (pos_sm - prev_centroid) * (1.0/dt); prev_centroid = pos_sm.copy()
                motion_speed = float(np.linalg.norm(d_pos))
                vx, vy = 0.0, 0.0
                if motion_speed >= 0.025:
                    gain = MOTION_GAIN
                    if left_drag or right_drag or pinch_state > 0: gain *= PRECISION_GAIN
                    d_pos_shaped = np.sign(d_pos) * (np.abs(d_pos) ** BALLISTIC_GAMMA)
                    vx, vy = float(d_pos_shaped[0]*gain), float(d_pos_shaped[1]*gain)
                    v_sm = vel_filt(np.array([vx,vy]), t=now); vx, vy = float(v_sm[0]), float(v_sm[1])
                    dvx, dvy = vx - prev_vx, vy - prev_vy; max_dv = MAX_JERK * dt
                    dv_norm = math.hypot(dvx, dvy)
                    if dv_norm > max_dv:
                        s = max_dv/(dv_norm+1e-9); vx=prev_vx+dvx*s; vy=prev_vy+dvy*s
                    prev_vx, prev_vy = vx, vy
                    s = math.hypot(vx,vy)
                    if s>MAX_SPEED:
                        f=MAX_SPEED/(s+1e-9); vx*=f; vy*=f
                else:
                    prev_vx, prev_vy = 0.0, 0.0

                # Suppress cursor motion during SVM scroll (trackpad-like)
                if not tf_scroll:
                    ix, iy = 0, 0
                    if vx!=0.0 or vy!=0.0:
                        dx, dy = vx*dt, vy*dt; fx = dx + frac_dx; fy = dy + frac_dy
                        ix=int(np.trunc(fx)); iy=int(np.trunc(fy))
                        frac_dx=fx-ix; frac_dy=fy-iy
                        if ix or iy: pyautogui.moveRel(ix, iy, duration=0)
                    if pinch_state > 0: move_accum += abs(ix) + abs(iy)

                # --- SVM-triggered DISPLACEMENT-BASED SCROLLING (continuous) ---
                if tf_scroll and idx_anchor_xy is not None:
                    # current index fingertip in pixels (smoothed)
                    idx_tip = lm_sm[8]
                    idx_px = np.array([idx_tip.x * w, idx_tip.y * h], np.float32)
                    idx_px_sm = idx_xy_filter(idx_px, t=now)

                    # optional slow anchor follow
                    follow_alpha = 1.0 - math.exp(-SCROLL_ANCHOR_FOLLOW_PER_S * dt)
                    follow_alpha = min(0.5, follow_alpha)
                    idx_anchor_xy = (1.0 - follow_alpha) * idx_anchor_xy + follow_alpha * idx_px_sm

                    disp = idx_px_sm - idx_anchor_xy  # +x right, +y down

                    # DEADZONE
                    def drop_deadzone(val, dz):
                        if abs(val) <= dz: return 0.0
                        return math.copysign(abs(val)-dz, val)
                    dy = drop_deadzone(float(disp[1]), SCROLL_DZ_PX)
                    dx = drop_deadzone(float(disp[0]), SCROLL_DZ_PX)

                    # Resolution-aware normalization (where ~80% of max speed happens)
                    norm_px = max(40.0, SCROLL_NORM_FRAC * min(screen_w, screen_h))

                    # Base ticks/sec from S-curve mapping
                    v_tps = _scroll_speed_tps(dy, norm_px, SCROLL_MIN_TPS_V, SCROLL_MAX_TPS_V)
                    h_tps = _scroll_speed_tps(dx, norm_px, SCROLL_MIN_TPS_H, SCROLL_MAX_TPS_H)

                    # Optional hold-acceleration (gently increases while you keep the gesture)
                    tf_hold_time += dt
                    accel_mult = 1.0 + (SCROLL_ACCEL_MULT_MAX - 1.0) * (1.0 - math.exp(-tf_hold_time / max(1e-6, SCROLL_ACCEL_TAU_S)))
                    v_tps *= accel_mult
                    h_tps *= accel_mult

                    # OS direction conventions
                    sign_v = -1.0 if not SCROLL_INVERT_Y else 1.0  # pyautogui.scroll positive = up
                    sign_h =  1.0 if not SCROLL_INVERT_X else -1.0

                    # Accumulate ticks with per-second semantics
                    tf_v_acc += sign_v * v_tps * dt
                    ticks_v = int(np.clip(np.trunc(tf_v_acc), -SCROLL_MAX_TPS_V * dt, SCROLL_MAX_TPS_V * dt))
                    tf_v_acc -= ticks_v
                    if ticks_v != 0:
                        pyautogui.scroll(int(ticks_v))

                    if HSCROLL_ENABLE:
                        tf_h_acc += sign_h * h_tps * dt
                        ticks_h = int(np.clip(np.trunc(tf_h_acc), -SCROLL_MAX_TPS_H * dt, SCROLL_MAX_TPS_H * dt))
                        tf_h_acc -= ticks_h
                        if ticks_h != 0:
                            try:
                                pyautogui.hscroll(int(ticks_h))
                            except Exception:
                                pass  # some platforms don't support hscroll
                else:
                    tf_hold_time = 0.0

            # --- HUD ---
            if HUD:
                status=[f"{int(1/dt)}fps", "OK" if not calibrating else "CAL"]
                status_color = (40, 220, 40)
                if pinch_state == 1: status.append(f"L-CLK{' DRAG' if left_drag else ''}")
                elif pinch_state == 2: status.append(f"R-CLK{' DRAG' if right_drag else ''}")  # fixed typo
                if tf_scroll: status.append("SVM-SCROLL")
                if open_frames>0: status.append(f"OPENx{open_frames}")
                if close_frames>0: status.append(f"CLOSEx{close_frames}")
                if task_view_active: status.append("TASK VIEW ON")
                if handed_label: status.append(f"HAND:{handed_label[0]}")
                if not svm_model: status.append("MODEL NOT LOADED"); status_color = (0, 0, 255)

                cv2.putText(frame, " | ".join(status), (10,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                cv2.putText(frame, "R=Recalibrate C=Center Q=quit", (10,h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (210,210,210), 2)

                # Simple displacement bar while scrolling (vertical)
                if tf_scroll and idx_anchor_xy is not None:
                    bar_x, bar_y, bar_w, bar_h = 10, 52, 140, 10
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (100,100,100), 1)
                    center = bar_x + bar_w // 2
                    dy_vis = (lm_sm[8].y * h) - float(idx_anchor_xy[1])
                    dy_vis = max(-120.0, min(120.0, dy_vis))
                    pct = dy_vis / 120.0
                    if pct >= 0:
                        cv2.rectangle(frame, (center, bar_y+1),
                                      (center + int((bar_w//2)*pct), bar_y + bar_h - 1),
                                      (40,220,40), -1)
                    else:
                        cv2.rectangle(frame, (center + int((bar_w//2)*pct), bar_y+1),
                                      (center, bar_y + bar_h - 1), (40,220,40), -1)


                landmark_list = mp_landmark.NormalizedLandmarkList(landmark=lm_sm)
                mp_drawing.draw_landmarks(
                    frame, landmark_list, mp.solutions.hands.HAND_CONNECTIONS,
                    mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                    mp.solutions.drawing_styles.get_default_hand_connections_style()
                )

        except Exception as e:
            print("Runtime error:", e)
            if left_drag: pyautogui.mouseUp()
            if right_drag: pyautogui.mouseUp(button='right')
            left_drag=False; right_drag=False
            tf_scroll=False; idx_anchor_xy=None
            tf_v_acc=0.0; tf_h_acc=0.0
            pinch_state=0; prev_curl_for_rt=None
            open_frames=close_frames=0
            pinch_confirm_counter=0
    else:
        if left_drag: pyautogui.mouseUp()
        if right_drag: pyautogui.mouseUp(button='right')
        left_drag=False; right_drag=False
        tf_scroll=False; idx_anchor_xy=None
        tf_v_acc=0.0; tf_h_acc=0.0
        pinch_state=0; prev_curl_for_rt=None
        open_frames=close_frames=0
        pinch_confirm_counter=0

    cv2.imshow("Air Trackpad (6-class SVM: pinch + SVM scroll + gestures)", frame)
    k=cv2.waitKey(1)&0xFF
    if k in (ord('q'), ord('Q')): break
    elif k in (ord('r'), ord('R')):
        calibrating=True; cal_buf.clear(); prev_centroid=None
        frac_dx=frac_dy=0.0; prev_vx=prev_vy=0.0
        if left_drag: pyautogui.mouseUp(); left_drag=False
        if right_drag: pyautogui.mouseUp(button='right'); right_drag=False
        tf_scroll=False; idx_anchor_xy=None; tf_v_acc=0.0; tf_h_acc=0.0
    elif k in (ord('c'), ord('C')):
        prev_centroid=None; frac_dx=frac_dy=0.0; prev_vx=prev_vy=0.0
        if left_drag: pyautogui.mouseUp(); left_drag=False
        if right_drag: pyautogui.mouseUp(button='right'); right_drag=False
        tf_scroll=False; idx_anchor_xy=None; tf_v_acc=0.0; tf_h_acc=0.0

cam.release(); hands.close(); cv2.destroyAllWindows()
