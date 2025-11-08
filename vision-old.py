#!/usr/bin/env python3
"""
vision_no_3D.py — Air Trackpad (STATIC area; Guided multi‑feature intent mapping, **2D‑only**)

Change summary (this build removes noisy 3D usage):
- Removed all reliance on landmark .z (depth) and 3D cross products
- Deleted facing (PALM/BACK) detection & locking; HUD and keys updated
- Dropped the `wrist_z` feature; all features are 2D
- Rewrote pitch to a robust 2D proxy (wrist.y − middle MCP.y)
- Kept all calibration & mapping (incl. polynomial IRLS, auto‑speed)
- Kept handedness normalization and mirror compensation (pure 2D)

Controls (updated)
  Q / ESC : quit
  [ / ]   : adjust pinch thresholds live
  - / =   : adjust scroll gain
  N       : re‑center neutral (features) to current pose
  , / .   : intent speed - / +
  ; / '   : intent deadzone - / +
  X / Y   : invert X / invert Y
  S       : swap X/Y
  T       : pure tilt (roll+pitch only) toggle

Run:
  --calibrate    : pinches + guided intent (NO active area)
  --tilt_cal     : guided intent‑only calibration (UPGRADED)
  --safe 1       : test without sending OS input

Config file: vision_config.json
"""

import argparse, math, time, json, os, traceback
from collections import deque
from statistics import median, mean
from datetime import datetime
import numpy as np
import cv2
import mediapipe as mp
import pyautogui

# ============== Logging ==============
LOG_PATH = "vision_log.txt"
def log_exc(where: str):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {where}\n")
            f.write(traceback.format_exc())
            f.write("\n")
    except Exception:
        pass

# ============== PyAutoGUI ==============
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0

# ============== Filters ==============
class OneEuroFilter:
    def __init__(self, freq=120.0, min_cutoff=1.2, beta=0.03, dcutoff=1.0):
        self.freq=freq; self.min_cutoff=min_cutoff; self.beta=beta; self.dcutoff=dcutoff
        self.x_prev=None; self.dx_prev=None; self.t_prev=None
    def _alpha(self,cutoff):
        tau=1.0/(2*math.pi*cutoff); te=1.0/self.freq
        return 1.0/(1.0+tau/te)
    def filter(self,x,t):
        if self.t_prev is None:
            self.t_prev=t; self.x_prev=x; self.dx_prev=0.0; return x
        dt=max(1e-6,t-self.t_prev); self.freq=1.0/dt; self.t_prev=t
        dx=(x-self.x_prev)*self.freq; a_d=self._alpha(self.dcutoff)
        dx_hat=a_d*dx+(1-a_d)*self.dx_prev if self.dx_prev is not None else dx
        self.dx_prev=dx_hat
        cutoff=self.min_cutoff+self.beta*abs(dx_hat); a=self._alpha(cutoff)
        x_hat=a*x+(1-a)*self.x_prev; self.x_prev=x_hat; return x_hat

class Kalman2D:
    def __init__(self, process_var=10.0, measure_var=0.6):
        self.dt = 1.0
        self.F = np.eye(4); self.F[0,2]=self.dt; self.F[1,3]=self.dt
        self.H = np.zeros((2,4)); self.H[0,0]=1.0; self.H[1,1]=1.0
        self.Q = np.eye(4)*process_var
        self.R = np.eye(2)*measure_var
        self.P = np.eye(4)
        self.x = np.zeros((4,1))
        self._last_t = None
    def feed(self, z, now):
        if self._last_t is None:
            self.dt = 1.0
        else:
            self.dt = max(1e-3, float(now - self._last_t))
        self._last_t = float(now)
        self.F[0,2] = self.dt; self.F[1,3] = self.dt
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        z = np.array(z, dtype=float).reshape(2,1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P
        return float(self.x[0,0]), float(self.x[1,0])

# ============== Helpers ==============
def l2(a,b): return math.hypot(a[0]-b[0], a[1]-b[1])
def _norm(v):
    n=np.linalg.norm(v)
    return v/n if n>1e-9 else np.zeros_like(v)
def _proj(u, v):  # project v onto u (assumes u unit)
    return np.dot(u, v) * u
def _cross_z(a, b):  # 2D z-cross
    return a[0]*b[1] - a[1]*b[0]
def _finite2(x, y): return np.isfinite(x) and np.isfinite(y)
def clamp(v, lo, hi): return max(lo, min(hi, v))

def _save_axis_fix():
    cfg.setdefault("axis_fix", {})
    cfg["axis_fix"]["invert_x"] = int(inv_x)
    cfg["axis_fix"]["invert_y"] = int(inv_y)
    cfg["axis_fix"]["swap_xy"]  = int(sw_xy)
    save_config(cfg)

# ============== Drawing (HUD) ==============
def draw_point(frame, pt01, color=(0,255,0), r=6, cross=True, label=None):
    h,w=frame.shape[:2]
    if pt01 is None or len(pt01)!=2: return
    x=float(pt01[0])*w; y=float(pt01[1])*h
    if not _finite2(x,y): return
    cx=int(np.clip(x,0,w-1)); cy=int(np.clip(y,0,h-1))
    cv2.circle(frame, (cx, cy), int(max(1,r)), color, -1, cv2.LINE_AA)
    if cross:
        cv2.line(frame, (cx-12, cy), (cx+12, cy), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy-12), (cx, cy+12), color, 1, cv2.LINE_AA)
    if label:
        cv2.putText(frame,label,(cx+8, cy-8),cv2.FONT_HERSHEY_SIMPLEX,0.55,color,2,cv2.LINE_AA)

def draw_line(frame, a01, b01, color=(0,200,255), thickness=2):
    h,w=frame.shape[:2]
    if a01 is None or b01 is None: return
    if len(a01)!=2 or len(b01)!=2: return
    ax=float(a01[0])*w; ay=float(a01[1])*h
    bx=float(b01[0])*w; by=float(b01[1])*h
    if not (_finite2(ax,ay) and _finite2(bx,by)): return
    ax=int(np.clip(ax, -32768, 32767)); ay=int(np.clip(ay, -32768, 32767))
    bx=int(np.clip(bx, -32768, 32767)); by=int(np.clip(by, -32768, 32767))
    cv2.line(frame, (int(ax), int(ay)), (int(bx), int(by)), color, int(max(1, thickness)), cv2.LINE_AA)

def draw_bar(frame, x, y, w, h, val, on_thr, off_thr, title="it", ok_color=(0,200,0), bad_color=(0,0,255)):
    cv2.rectangle(frame,(x,y),(x+w,y+h),(90,90,90),1)
    maxv = max(on_thr, off_thr)*1.5 if max(on_thr, off_thr)>0 else 1.0
    vpx = x + int(w * min(1.0, max(0.0, float(val)/maxv)))
    onx = x + int(w * min(1.0, max(0.0, float(on_thr)/maxv)))
    offx= x + int(w * min(1.0, max(0.0, float(off_thr)/maxv)))
    cv2.rectangle(frame,(x,y),(vpx,y+h),(60,60,60),-1)
    cv2.line(frame,(onx,y),(onx,y+h),(0,255,255),2)
    cv2.line(frame,(offx,y),(offx,y+h),(0,255,255),1)
    color = ok_color if val < on_thr else bad_color
    cv2.circle(frame,(vpx,y+h//2), max(1,h//2), color, -1, cv2.LINE_AA)
    cv2.putText(frame,f"{title}:{float(val):.3f}",(x,y-6),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1,cv2.LINE_AA)

def draw_axes(frame, origin01, u_end01, v_end01, scale=1.0):
    h,w=frame.shape[:2]
    ox=int(origin01[0]*w); oy=int(origin01[1]*h)
    u_end_px = (int(ox+scale*(u_end01[0]-origin01[0])*w), int(oy+scale*(u_end01[1]-origin01[1])*h))
    v_end_px = (int(ox+scale*(v_end01[0]-origin01[0])*w), int(oy+scale*(v_end01[1]-origin01[1])*h))
    cv2.arrowedLine(frame,(ox,oy),u_end_px, (0,255,0), 2, tipLength=0.25)
    cv2.arrowedLine(frame,(ox,oy),v_end_px, (255,0,0), 2, tipLength=0.25)
    tx_u = int(u_end_px[0] + 5); ty_u = int(u_end_px[1])
    tx_v = int(v_end_px[0] + 5); ty_v = int(v_end_px[1])
    cv2.putText(frame,"u",(tx_u, ty_u), cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1,cv2.LINE_AA)
    cv2.putText(frame,"v",(tx_v, ty_v), cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,0),1,cv2.LINE_AA)

# ============== Locks/Consensus ==============
class StillnessLock:
    def __init__(self, win_ms=220, px_std=1.4, unlock_px=4.0):
        self.win_s = win_ms/1000.0
        self.px_std = px_std
        self.unlock_px = unlock_px
        self.buf = deque(maxlen=48)
        self.locked = False
        self.lock_xy = (0.0, 0.0)
    def feed(self, x, y, t):
        self.buf.append((t, x, y))
        while self.buf and (self.buf[-1][0] - self.buf[0][0]) > self.win_s:
            self.buf.popleft()
        if len(self.buf) < 6:
            self.locked = False
            return False, (x, y)
        xs = [b[1] for b in self.buf]; ys = [b[2] for b in self.buf]
        mx = median(xs); my = median(ys)
        madx = median([abs(v - mx) for v in xs]); mady = median([abs(v - my) for v in ys])
        stdx = 1.4826 * madx; stdy = 1.4826 * mady
        still = (stdx < self.px_std) and (stdy < self.px_std)
        if self.locked:
            if math.hypot(x - self.lock_xy[0], y - self.lock_xy[1]) > self.unlock_px:
                self.locked = False; return False, (x, y)
            return True, self.lock_xy
        if still:
            self.locked = True; self.lock_xy = (mx, my); return True, self.lock_xy
        return False, (x, y)

class Consensus:
    def __init__(self, on_frames=3, off_frames=4):
        self.on_n=on_frames; self.off_n=off_frames
        self.count=0; self.state=False
    def update(self, cond):
        cond=bool(cond)
        if cond:
            self.count=min(self.on_n, self.count+1)
            if not self.state and self.count>=self.on_n: self.state=True
        else:
            self.count=max(-self.off_n, self.count-1)
            if self.state and self.count<=-self.off_n: self.state=False
        return self.state

class IntentGate:
    def __init__(self, calm_speed_px=800.0, calm_time=0.14):
        self.calm_speed=calm_speed_px; self.calm_time=calm_time
        self.speeds=deque(maxlen=14); self.times=deque(maxlen=14)
        self.last_dist=None; self.last_t=None
    def feed_speed(self, speed, t):
        self.speeds.append(float(speed)); self.times.append(float(t))
    def calm(self):
        if len(self.speeds)<2: return False
        t0,t1=self.times[0],self.times[-1]
        if (t1-t0) < self.calm_time: return False
        return max(self.speeds) < self.calm_speed
    def closing(self, dist, t):
        ok=False
        if self.last_dist is not None and self.last_t is not None:
            dt=max(1e-3, t-self.last_t)
            vel=(dist-self.last_dist)/dt
            ok = vel < -1.2
        self.last_dist=dist; self.last_t=t
        return ok

# ============== MediaPipe & features ==============
mp_hands = mp.solutions.hands

def hand_basis_from_landmarks(lm):
    wrist = np.array([lm[0].x,  lm[0].y], dtype=float)
    idx_m = np.array([lm[5].x,  lm[5].y], dtype=float)
    mid_m = np.array([lm[9].x,  lm[9].y], dtype=float)
    pky_m = np.array([lm[17].x, lm[17].y], dtype=float)
    u = _norm(pky_m - idx_m)
    v_raw = _norm(mid_m - wrist)
    v = _norm(v_raw - _proj(u, v_raw))
    if np.linalg.norm(u) < 1e-6: u = np.array([1.0, 0.0])
    if np.linalg.norm(v) < 1e-6: v = np.array([0.0, 1.0])
    if _cross_z(u, v) < 0: u = -u
    origin = wrist
    return origin, u, v

# NOTE: Removed 3D facing estimation. We keep a unified 2D basis and normalize across hands.

def roll_pitch_from_lm_2d(lm):
    """2D‑robust proxies for roll/pitch (no depth).
    - roll: vertical offset of pinky MCP vs index MCP (normalized by palm size)
    - pitch: wrist.y − middle MCP.y (normalized)
    """
    def g2(i): q=lm[i]; return float(q.x), float(q.y)
    wrist = g2(0); idx_m = g2(5); mid_m = g2(9); pky_m = g2(17)
    idx_t = g2(8); mid_t = g2(12); ring_t=g2(16); pky_t=g2(20)
    palm_size = l2(idx_m, pky_m) + l2(wrist, idx_m)
    palm_size = max(1e-4, palm_size)
    roll_raw  = (pky_m[1] - idx_m[1]) / palm_size
    pitch_raw = (wrist[1] - mid_m[1]) / palm_size
    return float(roll_raw), float(pitch_raw), float(palm_size)

FEATURE_NAMES = [
    "roll","pitch","aperture_it",
    "curl_idx","curl_mid","curl_rng","curl_pky",
    "splay_mp","tips_avg_y","wrist_y","palm_size","idx_to_mid_tip_y"
]

def compute_features(lm):
    def g2(i): q=lm[i]; return float(q.x), float(q.y)

    wrist = g2(0)
    idx_m, mid_m, rng_m, pky_m = g2(5), g2(9), g2(13), g2(17)
    idx_pip, mid_pip, rng_pip, pky_pip = g2(6), g2(10), g2(14), g2(18)
    idx_t, mid_t, rng_t, pky_t = g2(8), g2(12), g2(16), g2(20)
    th_t = g2(4)

    palm_size = l2(idx_m, pky_m) + l2(wrist, idx_m)
    palm_size = max(1e-4, palm_size)

    roll, pitch, _ = roll_pitch_from_lm_2d(lm)
    aperture_it = l2(idx_t, th_t) / palm_size
    def curl_y(tip, pip): return (tip[1] - pip[1]) / palm_size
    curl_idx = curl_y(idx_t, mid_pip if False else idx_pip)  # explicit idx_pip
    curl_mid = curl_y(mid_t, mid_pip)
    curl_rng = curl_y(rng_t, rng_pip)
    curl_pky = curl_y(pky_t, pky_pip)
    splay_mp  = l2(idx_m, pky_m) / palm_size
    tips_avg_y = (idx_t[1] + mid_t[1] + rng_t[1] + pky_t[1]) * 0.25
    wrist_y = wrist[1]
    idx_to_mid_tip_y = (idx_t[1] - mid_t[1]) / palm_size

    vec = np.array([
        roll, pitch, aperture_it,
        curl_idx, curl_mid, curl_rng, curl_pky,
        splay_mp, tips_avg_y, wrist_y, palm_size, idx_to_mid_tip_y
    ], dtype=float)
    return vec, {k: float(v) for k,v in zip(FEATURE_NAMES, vec)}

# ============== Config I/O ==============
CONFIG_PATH="vision_config.json"
def load_config():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH,"r") as f:
            try:
                return json.load(f)
            except Exception:
                return {}
    return {}

def save_config(cfg):
    with open(CONFIG_PATH,"w") as f: json.dump(cfg,f,indent=2)

# ============== Calibration UX helpers ==============
def _draw_lines(frame, lines, y0=28, color=(0,255,0)):
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, y0+i*24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

def _show(cap, hands, mirror, lines, overlay=None):
    ok, frame = cap.read()
    if not ok: return None, None, None
    if mirror: frame=cv2.flip(frame,1)
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    res=hands.process(rgb)
    if overlay is not None:
        try: overlay(frame, res)
        except Exception: pass
    _draw_lines(frame, lines)
    status="HAND: OK" if res.multi_hand_landmarks else "HAND: NOT DETECTED"
    cv2.putText(frame, status, (10, frame.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0,255,0) if res.multi_hand_landmarks else (0,0,255), 2, cv2.LINE_AA)
    cv2.imshow("Calibration", frame)
    key=cv2.waitKey(1)&0xFF
    lm=res.multi_hand_landmarks[0].landmark if res.multi_hand_landmarks else None
    return frame, key, lm

def _record_feature_stream(cap, hands, mirror, label, hint, seconds=1.2):
    collecting=False
    remain=float(seconds)
    samples=[]

    def overlay(frame, res):
        nonlocal collecting, remain, samples
        cv2.putText(frame, f"{label}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,255), 2, cv2.LINE_AA)
        cv2.putText(frame, hint, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1, cv2.LINE_AA)
        cv2.putText(frame, "S=start  SPACE=accept  Q/ESC=cancel", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1, cv2.LINE_AA)
        if collecting:
            cv2.putText(frame, f"collecting… {remain:0.2f}s", (10, 116), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,220,0), 2, cv2.LINE_AA)
        if res.multi_hand_landmarks:
            lm=res.multi_hand_landmarks[0].landmark
            vec,_=compute_features(lm)
            if collecting: samples.append(vec)
        else:
            if collecting:
                cv2.putText(frame, "hand lost — timer paused", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2, cv2.LINE_AA)

    while True:
        _, key, _ = _show(cap, hands, mirror, [], overlay)
        if key in (ord('q'),27): return None
        if key in (ord('s'),ord('S')):
            collecting=True; t_last=time.time(); break

    while True:
        t_now=time.time()
        _, key, lm = _show(cap, hands, mirror, [], overlay)
        if key in (ord('q'),27): return None
        if key == ord(' '): break
        if lm is not None:
            remain -= (t_now - t_last)
            if remain <= 0.0: break
        t_last = t_now

    return samples if samples else []

# ============== Upgraded multi-scenario tilt calibration ===========
DIRS = {
    "UP":    (0.0, -1.0),
    "DOWN":  (0.0, +1.0),
    "LEFT":  (-1.0, 0.0),
    "RIGHT": (+1.0, 0.0),
    "UR":    (+1.0/math.sqrt(2), -1.0/math.sqrt(2)),
    "UL":    (-1.0/math.sqrt(2), -1.0/math.sqrt(2)),
    "DR":    (+1.0/math.sqrt(2), +1.0/math.sqrt(2)),
    "DL":    (-1.0/math.sqrt(2), +1.0/math.sqrt(2)),
}

def _segments_plus():
    """Each: (label, hint, takes, target_vec, seconds, require_idx_pinch, require_mid_pinch)"""
    segs = []
    segs += [("NEUTRAL", "Relax your hand; natural posture.", 3, (0.0,0.0), 1.6, False, False)]
    for d in ["UP","DOWN","LEFT","RIGHT"]:
        segs += [(f"GENTLE {d}", "Small nudge in that direction.", 2, DIRS[d], 1.2, False, False)]
    for d in ["UP","DOWN","LEFT","RIGHT"]:
        vx, vy = DIRS[d]
        segs += [(f"DECISIVE {d}", "A bit stronger in that direction.", 2, (1.6*vx, 1.6*vy), 1.0, False, False)]
    for d in ["UR","UL","DR","DL"]:
        segs += [(f"DIAGONAL {d}", "Aim diagonally with your hand intent.", 2, DIRS[d], 1.2, False, False)]
    for d in ["UP","DOWN","LEFT","RIGHT"]:
        segs += [(f"DRAG {d}", "Hold INDEX+THUMB pinch while moving.", 1, DIRS[d], 1.2, True, False)]
    for d in ["UP","DOWN"]:
        segs += [(f"SCROLL {d}", "Hold MIDDLE+THUMB pinch while moving.", 1, DIRS[d], 1.2, False, True)]
    return segs

def _record_stream_plus(cap, hands, mirror, title, hint, seconds=1.2,
                        require_idx_pinch=False, require_mid_pinch=False):
    collecting=False
    remain=float(seconds)
    samples=[]
    pinch_msg=""
    if require_idx_pinch: pinch_msg="[Hold INDEX+THUMB pinch]"
    if require_mid_pinch: pinch_msg="[Hold MIDDLE+THUMB pinch]"

    def overlay(frame, res):
        nonlocal collecting, remain, samples
        cv2.putText(frame, f"{title}", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2, cv2.LINE_AA)
        cv2.putText(frame, hint, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220,220,220), 1, cv2.LINE_AA)
        if pinch_msg:
            cv2.putText(frame, pinch_msg, (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,220,220), 1, cv2.LINE_AA)
        cv2.putText(frame, "S=start  SPACE=accept  Q=cancel", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1, cv2.LINE_AA)
        if collecting:
            cv2.putText(frame, f"collecting… {remain:0.2f}s", (10, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,220,0), 2, cv2.LINE_AA)
        if res.multi_hand_landmarks:
            lm=res.multi_hand_landmarks[0].landmark
            vec,_ = compute_features(lm)
            if collecting: samples.append(vec)
        else:
            if collecting:
                cv2.putText(frame, "hand lost — timer paused", (10, 162), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,255), 2, cv2.LINE_AA)

    while True:
        _, key, _ = _show(cap, hands, mirror, [], overlay)
        if key in (ord('q'),27): return None
        if key in (ord('s'),ord('S')):
            collecting=True; t_last=time.time(); break

    while True:
        t_now=time.time()
        _, key, lm = _show(cap, hands, mirror, [], overlay)
        if key in (ord('q'),27): return None
        if key == ord(' '): break
        if lm is not None:
            remain -= (t_now - t_last)
            if remain <= 0.0: break
        t_last = t_now

    return samples if samples else []

# ----- Robust regression helpers -----
def huber_weights(residuals, delta=1.5):
    r = np.linalg.norm(residuals, axis=1)
    w = np.ones_like(r)
    mask = r > delta
    w[mask] = (delta / r[mask])
    return w

def build_design_matrix(X_norm: np.ndarray) -> np.ndarray:
    X2 = X_norm * X_norm
    ones = np.ones((X_norm.shape[0], 1), dtype=float)
    Phi = np.concatenate([ones, X_norm, X2], axis=1)
    return Phi

def robust_ridge_fit(Phi: np.ndarray, Y: np.ndarray, l2=2e-3, iters=7, huber_delta=1.2) -> np.ndarray:
    N, P = Phi.shape
    W = np.linalg.pinv(Phi.T @ Phi + l2*np.eye(P)) @ (Phi.T @ Y)
    for _ in range(iters):
        R = Y - Phi @ W
        w = huber_weights(R, delta=huber_delta)
        W = np.linalg.pinv(Phi.T @ (w[:,None]*Phi) + l2*np.eye(P)) @ (Phi.T @ (w[:,None]*Y))
    return W

def guided_intent_calibration(camera=0, mirror=1, res="640x480"):
    """
    UPGRADED: robust multi-scenario calibration with polynomial mapper and IRLS,
    plus auto‑normalized speed + practical deadzone and feature culling (2D‑only).
    """
    print("\n=== Guided Multi-Scenario Intent Calibration (integrated; no active-area; 2D-only) ===")
    w_str,h_str=res.split("x"); cap_w,cap_h=int(w_str),int(h_str)
    cap=cv2.VideoCapture(camera, cv2.CAP_DSHOW if os.name=="nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,cap_w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,cap_h); cap.set(cv2.CAP_PROP_FPS,60)
    hands=mp_hands.Hands(static_image_mode=False,max_num_hands=1,
                         min_detection_confidence=0.5,min_tracking_confidence=0.5,model_complexity=1)

    segs = _segments_plus()
    all_X = []
    all_T = []
    neu_buf = []

    for (label, hint, takes, v, seconds, need_idx, need_mid) in segs:
        for k in range(takes):
            s = _record_stream_plus(cap, hands, bool(mirror),
                                    f"{label}  (take {k+1}/{takes})", hint,
                                    seconds=seconds,
                                    require_idx_pinch=need_idx,
                                    require_mid_pinch=need_mid)
            if s is None:
                print("Calibration cancelled."); cap.release(); cv2.destroyAllWindows(); return
            if not s:
                s = _record_stream_plus(cap, hands, bool(mirror),
                                        f"{label}  (retry)", hint,
                                        seconds=seconds,
                                        require_idx_pinch=need_idx,
                                        require_mid_pinch=need_mid)
                if s is None or not s:
                    print("Calibration cancelled."); cap.release(); cv2.destroyAllWindows(); return

            S = np.stack(s, axis=0)
            if "NEUTRAL" in label:
                neu_buf.append(S)
            else:
                all_X.append(S)
                all_T.append(np.tile(np.array(v, dtype=float)[None,:], (S.shape[0],1)))

    cap.release(); cv2.destroyAllWindows()

    if not neu_buf:
        print("No neutral samples recorded; abort."); return
    neu_all = np.concatenate(neu_buf, axis=0)
    mu = np.median(neu_all, axis=0)

    if not all_X:
        print("No directional samples recorded; abort."); return
    X_raw = np.concatenate(all_X, axis=0)
    V = np.concatenate(all_T, axis=0)

    # Robust per-feature scale
    Tn = X_raw - mu[None,:]
    mad = np.median(np.abs(Tn), axis=0)
    # floor sigma a bit higher to avoid crazy sensitivity
    sigma = np.where(mad < 2e-3, 2e-3, mad)

    # Normalize
    Xn = Tn / sigma[None,:]

    # Deadzone from magnitude (softer & practical clamp)
    mags = np.linalg.norm(Xn, axis=1)
    dz_mag = float(np.percentile(mags, 35)) * 0.85
    dz_mag = float(np.clip(dz_mag, 0.08, 0.40))

    # Polynomial design + robust fit
    Phi = build_design_matrix(Xn)  # (N, 1 + D + D)
    W = robust_ridge_fit(Phi, V, l2=2e-3, iters=7, huber_delta=1.2)  # (P, 2)

    # Diagnostics
    pred = Phi @ W
    err = np.linalg.norm(V - pred, axis=1)
    mae = float(np.mean(err))
    p75 = float(np.percentile(err, 75))
    print(f"[fit] samples={Xn.shape[0]}  MAE={mae:.3f}  P75={p75:.3f}  dz_mag={dz_mag:.3f}")

    # ---- Feature culling (example: none by default in 2D build) ----
    keep_mask = [True]*len(FEATURE_NAMES)

    # ---- Auto‑normalize speed ----
    target_px_per_s = 3200.0
    mags_pred = np.linalg.norm(pred, axis=1)
    mags_nonzero = mags_pred[mags_pred > 1e-6] if mags_pred.size else np.array([1.0])
    med_mag = float(np.median(mags_nonzero)) if mags_nonzero.size else 1.0
    med_mag = max(med_mag, 1e-3)
    auto_speed = target_px_per_s / med_mag
    auto_speed = float(np.clip(auto_speed, 1200.0, 5200.0))
    print(f"[fit] auto speed: {auto_speed:.1f} px/s per unit intent (median intent mag={med_mag:.3f})")

    # Persist
    cfg=load_config()
    intent = cfg.setdefault("intent", {})
    intent["feature_names"] = FEATURE_NAMES
    intent["mu"] = [float(v) for v in mu.tolist()]
    intent["sigma"] = [float(s) for s in sigma.tolist()]
    intent["dz_mag"] = float(dz_mag)
    intent["speed"] = float(auto_speed)
    intent["auto_speed"] = float(auto_speed)
    intent["poly_degree"] = 2
    intent["design_has_bias"] = True
    intent["W_poly"] = [[float(W[i,0]), float(W[i,1])] for i in range(W.shape[0])]
    # Backward‑compat linear block from W
    D = len(FEATURE_NAMES)
    M_equiv = np.zeros((D,2), dtype=float)
    M_equiv[:,0] = W[1:1+D, 0]
    M_equiv[:,1] = W[1:1+D, 1]
    intent["M"] = [[float(M_equiv[i,0]), float(M_equiv[i,1])] for i in range(D)]
    intent["keep_mask"] = list(bool(x) for x in keep_mask)

    for k in ("active_area",):
        if k in cfg: del cfg[k]

    save_config(cfg)
    print(f"Saved guided intent calibration → {CONFIG_PATH}")
    print("Tip: runtime prefers W_poly automatically; speed was auto‑set. Use ',' and '.' to fine‑tune.")

# ============== Pinch calibration only (no active area) ==============
def _record_pinches(cap,h,mirror,label,tip_idx,thumb_idx=4):
    samples=[]
    def overlay(frame, res):
        if res.multi_hand_landmarks:
            lm=res.multi_hand_landmarks[0].landmark
            tip=(lm[tip_idx].x,lm[tip_idx].y); th=(lm[thumb_idx].x,lm[thumb_idx].y)
            draw_point(frame, tip, color=(0,200,255), r=6, label="TIP")
            draw_point(frame, th,  color=(255,180,80), r=6, label="TH")
            draw_line(frame, tip, th, color=(0,220,255), thickness=3)
            d=l2(tip,th)
            draw_bar(frame, 10, 50, 260, 14, d, on_thr=max(0.01,d*0.6), off_thr=max(0.02,d*0.9),
                     title="dist", ok_color=(0,180,0), bad_color=(0,0,180))
            if samples:
                mmin=min(samples); mmax=max(samples); mav=mean(samples)
                cv2.putText(frame,f"min:{mmin:.3f}  max:{mmax:.3f}  avg:{mav:.3f}",
                            (10, 50+14+18), cv2.FONT_HERSHEY_SIMPLEX,0.55,(255,255,255),1,cv2.LINE_AA)
    while True:
        _,key,lm=_show(cap,h,mirror,[label,"S=start pinches  SPACE=stop","Q/ESC=abort"], overlay)
        if key in (ord('q'),27): return []
        if key in (ord('s'),ord('S')) and lm is not None: break
    while True:
        _,key,lm=_show(cap,h,mirror,[label+" — RECORDING…","Do several QUICK pinches","SPACE=finish"], overlay)
        if key in (ord('q'),27): return []
        if key==ord(' '): break
        if lm:
            samples.append(l2((lm[tip_idx].x, lm[tip_idx].y), (lm[thumb_idx].x, lm[thumb_idx].y)))
    if not samples: return _record_pinches(cap,h,mirror,label,tip_idx,thumb_idx)
    return samples

def _quantile(a,q,fb=0.03):
    if not a: return fb
    arr=sorted(a); idx=int(max(0,min(len(arr)-1,q*(len(arr)-1))))
    return float(arr[idx])

def calibrate_full(camera=0, mirror=1, res="640x480"):
    """
    Full calibration WITHOUT active area:
      1) Pinches
      2) Guided intent (multi‑scenario + IRLS + auto‑speed)
    """
    print("\n=== Full Calibration (pinches + guided intent; no active‑area; 2D‑only) ===")
    w_str,h_str=res.split("x"); cap_w,cap_h=int(w_str),int(h_str)
    cap=cv2.VideoCapture(camera, cv2.CAP_DSHOW if os.name=="nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,cap_w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,cap_h); cap.set(cv2.CAP_PROP_FPS,60)
    hands=mp_hands.Hands(static_image_mode=False,max_num_hands=1,
                         min_detection_confidence=0.5,min_tracking_confidence=0.5,model_complexity=1)

    # Pinches only
    idx_d=_record_pinches(cap,hands,bool(mirror),"Pinches: INDEX+THUMB (left click/drag)",8)
    if not idx_d: print("Calibration aborted."); cap.release(); cv2.destroyAllWindows(); return
    mid_d=_record_pinches(cap,hands,bool(mirror),"Pinches: MIDDLE+THUMB (right/scroll)",12)
    if not mid_d: print("Calibration aborted."); cap.release(); cv2.destroyAllWindows(); return

    cap.release(); cv2.destroyAllWindows()

    cfg=load_config()
    cfg.update({
        "pinch_idx_on":_quantile(idx_d,0.22,0.03),"pinch_idx_off":_quantile(idx_d,0.42,0.05),
        "pinch_mid_on":_quantile(mid_d,0.22,0.03),"pinch_mid_off":_quantile(mid_d,0.42,0.05),
        "dead_zone_px":4.0,
        "one_euro_min_cutoff":1.2, "one_euro_beta":0.03
    })
    if "active_area" in cfg: del cfg["active_area"]
    save_config(cfg)
    print("Saved pinch thresholds →", CONFIG_PATH)

    # Intent (UPGRADED + auto speed; no active‑area)
    guided_intent_calibration(camera=camera, mirror=mirror, res=res)

# ============== Main ==============

def main():
    ap=argparse.ArgumentParser(description="Laptop webcam → Air Trackpad (Static area; Guided multi‑feature intent mapping, 2D‑only)")
    ap.add_argument("--camera",type=int,default=0)
    ap.add_argument("--mirror",type=int,default=1)
    ap.add_argument("--res",type=str,default="640x480")
    ap.add_argument("--show",type=int,default=1)
    ap.add_argument("--min_conf",type=float,default=0.5)
    ap.add_argument("--max_hands",type=int,default=1)
    ap.add_argument("--cursor_gain",type=float,default=1.0)
    ap.add_argument("--calibrate",action="store_true", help="pinches + guided intent (no active‑area)")
    ap.add_argument("--tilt_cal",action="store_true", help="guided intent‑only calibration (upgraded)")
    ap.add_argument("--safe",type=int,default=0,help="1 = no OS input")
    ap.add_argument("--invert_x", type=int, default=0, help="1 = invert X axis")
    ap.add_argument("--invert_y", type=int, default=0, help="1 = invert Y axis")
    ap.add_argument("--swap_xy",  type=int, default=0, help="1 = swap X/Y after mapping")
    ap.add_argument("--pure_tilt", type=int, default=0, help="1 = only roll+pitch drive intent (runtime)")
    ap.add_argument("--tilt_bias", type=float, default=0.7, help="[0..1] Blend favoring tilt over fingers: 1.0 = tilt-only blend, 0 = original mix")

    args=ap.parse_args()

    if args.calibrate:
        calibrate_full(args.camera,args.mirror,args.res); return
    if args.tilt_cal:
        guided_intent_calibration(args.camera,args.mirror,args.res); return

    # Camera
    try:
        w_str,h_str=args.res.split("x"); cap_w,cap_h=int(w_str),int(h_str)
    except Exception:
        cap_w,cap_h=640,480
    cap=cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if os.name=="nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,cap_w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,cap_h); cap.set(cv2.CAP_PROP_FPS,60)
    if not cap.isOpened():
        print("ERROR: Could not open camera", args.camera); return
    cv2.setUseOptimized(True)

    try:
        screen_w,screen_h=pyautogui.size()
    except Exception:
        screen_w, screen_h = 1920, 1080

    draw = mp.solutions.drawing_utils
    hands=mp.solutions.hands.Hands(static_image_mode=False,max_num_hands=args.max_hands,
                                   min_detection_confidence=args.min_conf,min_tracking_confidence=0.5,
                                   model_complexity=1)

    # Smoothing
    fx=OneEuroFilter(min_cutoff=1.2,beta=0.03); fy=OneEuroFilter(min_cutoff=1.2,beta=0.03)
    kf=Kalman2D(process_var=10.0, measure_var=0.6)

    # Load config
    cfg=load_config()
    pinch_idx_on=cfg.get("pinch_idx_on", None); pinch_idx_off=cfg.get("pinch_idx_off", None)
    pinch_mid_on=cfg.get("pinch_mid_on", None); pinch_mid_off=cfg.get("pinch_mid_off", None)
    fx.min_cutoff=float(cfg.get("one_euro_min_cutoff",fx.min_cutoff)); fy.min_cutoff=fx.min_cutoff
    fx.beta=float(cfg.get("one_euro_beta",fx.beta)); fy.beta=fx.beta
    axis_cfg = cfg.get("axis_fix", {})
    global inv_x, inv_y, sw_xy
    inv_x = bool(int(axis_cfg.get("invert_x", args.invert_x)))
    inv_y = bool(int(axis_cfg.get("invert_y", args.invert_y)))
    sw_xy = bool(int(axis_cfg.get("swap_xy",  args.swap_xy)))

    # Intent mapping with validation
    intent_cfg = cfg.get("intent", {})
    D = len(FEATURE_NAMES)
    mu = np.array(intent_cfg.get("mu", [0.0]*D), dtype=float)
    sigma = np.array(intent_cfg.get("sigma", [1.0]*D), dtype=float)

    # Preferred polynomial mapping if present
    W_poly_list = intent_cfg.get("W_poly", None)
    poly_degree = int(intent_cfg.get("poly_degree", 1))
    design_has_bias = bool(intent_cfg.get("design_has_bias", True))
    has_poly = (W_poly_list is not None) and (poly_degree == 2) and design_has_bias

    M_list  = intent_cfg.get("M", None)  # backward‑compat linear map
    raw_dz_mag = float(intent_cfg.get("dz_mag", 0.18))
    intent_speed = float(intent_cfg.get("speed", 3200.0))
    keep_mask = intent_cfg.get("keep_mask", None)
    if keep_mask is not None and len(keep_mask) != D:
        keep_mask = None  # ignore malformed

    # Sanitise vectors
    if mu.shape[0] != D: mu = np.pad(mu, (0, D-mu.shape[0]))[:D]
    if sigma.shape[0] != D: sigma = np.pad(sigma, (0, D - sigma.shape[0]))[:D]
    sigma = np.where(np.abs(sigma) < 2e-3, 2e-3, sigma)

    # Practical clamp for dz
    dz_mag = min(0.40, max(0.08, raw_dz_mag))
    if abs(dz_mag - raw_dz_mag) > 1e-6:
        print(f"[intent] Adjusted deadzone from {raw_dz_mag:.2f} → {dz_mag:.2f} (normalized)")

    if has_poly:
        W_poly = np.array(W_poly_list, dtype=float)  # (1+2D, 2)
        A_lin = W_poly[1:1+D, :]            # (D,2)
        B_quad = W_poly[1+D:1+2*D, :]       # (D,2)
    elif (M_list is None) or (len(M_list) != D):
        print("[intent] No learned mapping; falling back to roll/pitch.")
        M = np.zeros((D,2), dtype=float)
        i_roll = FEATURE_NAMES.index("roll"); i_pitch=FEATURE_NAMES.index("pitch")
        M[i_roll,0] = +1.0; M[i_pitch,1]= +1.0
        mu = np.zeros(D, dtype=float); sigma = np.ones(D, dtype=float); dz_mag = 0.18
        has_poly = False
    else:
        M = np.array(M_list, dtype=float).reshape(D,2)
        has_poly = False

    # Gestures
    pinch_on_k, pinch_off_k = 0.30, 0.40
    scroll_gain=275.0
    SCROLL_MIN = 0.004

    L_HOLD = 0.20; L_MOVE = 18.0
    R_HOLD = 0.28; R_MOVE = 18.0
    CLICK_MAX_MOVE = 8.0
    COOLDOWN = 0.33

    left_cc = Consensus(on_frames=2, off_frames=4)
    right_cc= Consensus(on_frames=3, off_frames=4)
    drag_mode=False; scroll_mode=False
    last_gesture_ts = 0.0

    left_prev_state=False; right_prev_state=False
    left_start_time=None;  right_start_time=None
    left_start_xy=(0.0,0.0); right_start_xy=(0.0,0.0)

    ig_left=IntentGate(calm_speed_px=800.0, calm_time=0.14)
    ig_right=IntentGate(calm_speed_px=800.0, calm_time=0.14)

    idx_hist=deque(maxlen=5); th_hist=deque(maxlen=5)
    feat_hist=deque(maxlen=5)
    scroll_hist=deque(maxlen=6)
    still = StillnessLock(win_ms=220, px_std=1.4, unlock_px=4.0)

    # Cursor state
    try:
        cur_x, cur_y = pyautogui.position()
    except Exception:
        cur_x, cur_y = screen_w*0.5, screen_h*0.6
    last_out=(cur_x,cur_y)

    # HUD helpers
    no_intent_timer = [0.0]
    gesture_label = ["IDLE"]
    gesture_label_until = [0.0]

    # ---- NEW: baseline palm size for stable auto thresholds ----
    baseline_palm_samples = deque(maxlen=40)
    baseline_palm = [None]  # set once we have enough non‑pinch frames

    last_time = time.time()
    while True:
        try:
            now=time.time(); dt = now - last_time; last_time = now
            ok,frame=cap.read()
            if not ok: break
            if args.mirror: frame=cv2.flip(frame,1)
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            res=hands.process(rgb)
            info=[]

            if res.multi_hand_landmarks:
                try:
                    hand=res.multi_hand_landmarks[0]; lm=hand.landmark
                    if lm is None or len(lm)<21: raise RuntimeError("Landmarks incomplete")

                    def p2(i): li=lm[i]; return (float(li.x), float(li.y))
                    wrist=p2(0); index_tip, thumb_tip = p2(8), p2(4)
                    index_mcp, pinky_mcp = p2(5), p2(17)

                    idx_hist.append(index_tip); th_hist.append(thumb_tip)
                    idx_s=(float(median([q[0] for q in idx_hist])), float(median([q[1] for q in idx_hist])))
                    th_s =(float(median([q[0] for q in th_hist])),  float(median([q[1] for q in th_hist])))
                    d_it=l2(idx_s,th_s); d_mt=l2(p2(12),p2(4))

                    palm_size = l2(index_mcp,pinky_mcp)+l2(wrist,index_mcp); palm_size=max(1e-4,palm_size)

                    # ---- Auto thresholds from a stable baseline palm size (2D‑only) ----
                    if (pinch_idx_on is None or pinch_idx_off is None or
                        pinch_mid_on is None or pinch_mid_off is None):
                        not_pinch = (d_it > 0.55 * palm_size)
                        if baseline_palm[0] is None and not_pinch:
                            baseline_palm_samples.append(palm_size)
                            if len(baseline_palm_samples) >= 12:
                                baseline_palm[0] = float(median(baseline_palm_samples))
                        base = baseline_palm[0] if baseline_palm[0] is not None else palm_size
                        pinch_idx_on  = pinch_on_k  * base
                        pinch_idx_off = pinch_off_k * base
                        pinch_mid_on  = pinch_idx_on
                        pinch_mid_off = pinch_idx_off

                    # Handedness normalization (2D‑only): ensure u points to screen‑right for both hands
                    handed = None
                    try:
                        if hasattr(res, "multi_handedness") and res.multi_handedness:
                            handed = res.multi_handedness[0].classification[0].label  # "Left" / "Right" in CURRENT image space
                    except Exception:
                        handed = None

                    is_mirrored = bool(args.mirror)
                    if is_mirrored and handed in ("Left", "Right"):
                        handed = "Left" if handed == "Right" else "Right"

                    origin,u_vec,v_vec = hand_basis_from_landmarks(lm)
                    if handed == "Left":
                        u_vec = -u_vec

                    # ===== MULTI‑FEATURE INTENT (2D) =====
                    feat_vec, _ = compute_features(lm)
                    if int(args.pure_tilt):
                        i_roll = FEATURE_NAMES.index("roll"); i_pitch = FEATURE_NAMES.index("pitch")
                        for i in range(len(FEATURE_NAMES)):
                            if i not in (i_roll, i_pitch):
                                feat_vec[i] = mu[i]

                    if keep_mask is not None:
                        for i, keep in enumerate(keep_mask):
                            if not keep:
                                feat_vec[i] = mu[i]
                    feat_hist.append(feat_vec)
                    feat_med = np.median(np.stack(list(feat_hist), axis=0), axis=0)

                    x = (feat_med - mu) / sigma

                    # --- Tilt-dominant blending ---
                    tilt_alpha = float(max(0.0, min(1.0, getattr(args, "tilt_bias", 0.7))))
                    i_roll = FEATURE_NAMES.index("roll"); i_pitch = FEATURE_NAMES.index("pitch")
                    x_tilt = np.zeros_like(x); x_tilt[i_roll] = x[i_roll]; x_tilt[i_pitch] = x[i_pitch]

                    if has_poly:
                        Phi_all  = np.concatenate([np.array([1.0]), x,      x*x], axis=0)
                        Phi_tilt = np.concatenate([np.array([1.0]), x_tilt, x_tilt*x_tilt], axis=0)
                        v_all  = Phi_all  @ W_poly
                        v_tilt = Phi_tilt @ W_poly
                    else:
                        v_all  = x      @ M
                        v_tilt = x_tilt @ M
                    v_dir = tilt_alpha * v_tilt + (1.0 - tilt_alpha) * v_all

                    # ----- Axis fixes (swap/invert) BEFORE deadzone -----
                    vx_m, vy_m = float(v_dir[0]), float(v_dir[1])
                    if sw_xy:
                        vx_m, vy_m = vy_m, vx_m
                    if inv_x:
                        vx_m = -vx_m
                    if inv_y:
                        vy_m = -vy_m
                    v_dir = np.array([vx_m, vy_m], dtype=float)

                    mag_dir = math.hypot(float(v_dir[0]), float(v_dir[1]))
                    if mag_dir < 1e-6:
                        no_intent_timer[0] += dt
                    else:
                        no_intent_timer[0] = 0.0

                    # Softer deadzone + easing gain
                    def soft_deadzone_2d(vx, vy, dz):
                        mag = math.hypot(vx, vy)
                        if mag <= dz: return 0.0, 0.0
                        s = (mag - dz) / max(1e-6, (1.0 - dz))
                        s = min(1.0, max(0.0, s))
                        gain = s*(0.60 + 0.40*s)
                        return (vx / mag) * gain, (vy / mag) * gain

                    vx_dz, vy_dz = soft_deadzone_2d(v_dir[0], v_dir[1], dz_mag)

                    # Speed shaping
                    speed_gain = max(1200.0, min(5200.0, intent_speed))
                    vx = clamp(vx_dz * speed_gain * args.cursor_gain, -3800.0, 3800.0)
                    vy = clamp(vy_dz * speed_gain * args.cursor_gain, -3800.0, 3800.0)

                    try:
                        cur_x, cur_y = pyautogui.position()
                    except Exception:
                        pass
                    cur_x = float(np.clip(cur_x + vx * dt, 0, screen_w-1))
                    cur_y = float(np.clip(cur_y + vy * dt, 0, screen_h-1))

                    kx, ky = kf.feed((cur_x, cur_y), now)
                    x_f = fx.filter(kx, now); y_f = fy.filter(ky, now)
                    locked, (x_still, y_still) = still.feed(x_f, y_f, now)
                    x_out, y_out = (x_still, y_still) if locked else (x_f, y_f)

                    if not args.safe: pyautogui.moveTo(x_out, y_out)
                    last_out=(x_out,y_out)
                    cur_x, cur_y = x_out, y_out

                    # ---------- Gestures ----------
                    speed_now = math.hypot(vx,vy)
                    ig_left.feed_speed(speed_now, now); ig_right.feed_speed(speed_now, now)

                    # Left (drag/click)
                    left_intent = (
                        (ig_left.closing(d_it, now) and d_it < (pinch_idx_on * 1.05))
                        or (d_it < (pinch_idx_on * 0.92))
                        or (d_it < pinch_idx_on and left_cc.state)
                    )
                    desired_left = False if d_it > pinch_idx_off else left_intent
                    prev_left_state = left_cc.state
                    left_state = left_cc.update(desired_left)

                    # Right (scroll/right-click)
                    right_intent = (
                        (ig_right.calm() and ig_right.closing(d_mt, now) and d_mt < (pinch_mid_on * 1.05))
                        or (d_mt < (pinch_mid_on * 0.92))
                        or (d_mt < pinch_mid_on and right_cc.state)
                    )
                    desired_right = False if d_mt > pinch_mid_off else right_intent
                    prev_right_state = right_cc.state
                    right_state = right_cc.update(desired_right)

                    can_gesture = (now - last_gesture_ts) > COOLDOWN

                    # --- Left edges: clicks / drag mode ---
                    if left_state and not prev_left_state:
                        left_start_time = now; left_start_xy = last_out
                    if not left_state and prev_left_state:
                        if left_start_time is not None:
                            hold = now - left_start_time
                            moved = math.hypot(last_out[0]-left_start_xy[0], last_out[1]-left_start_xy[1])
                            if not drag_mode:
                                if hold < L_HOLD and moved <= CLICK_MAX_MOVE and can_gesture:
                                    if not args.safe: pyautogui.click()
                                    last_gesture_ts = now
                                    gesture_label[0] = "LEFT_CLICK"
                                    gesture_label_until[0] = now + 0.6
                            else:
                                if not args.safe: pyautogui.mouseUp()
                                drag_mode=False; last_gesture_ts=now
                                gesture_label[0] = "IDLE"
                                gesture_label_until[0] = now + 0.4
                        left_start_time=None
                    if left_state and not drag_mode and left_start_time is not None:
                        hold = now - left_start_time
                        moved = math.hypot(last_out[0]-left_start_xy[0], last_out[1]-left_start_xy[1])
                        if (hold >= L_HOLD or moved > L_MOVE) and can_gesture:
                            if not args.safe: pyautogui.mouseDown()
                            drag_mode=True; last_gesture_ts=now
                            gesture_label[0] = "DRAG"
                            gesture_label_until[0] = float("inf")

                    # --- Right edges: right‑click / scroll mode ---
                    if right_state and not prev_right_state:
                        right_start_time = now; right_start_xy = last_out
                    if not right_state and prev_right_state:
                        if right_start_time is not None:
                            hold = now - right_start_time
                            moved = math.hypot(last_out[0]-right_start_xy[0], last_out[1]-right_start_xy[1])
                            if not scroll_mode:
                                if hold < R_HOLD and moved <= R_MOVE and can_gesture:
                                    if not args.safe: pyautogui.click(button="right")
                                    last_gesture_ts=now
                                    gesture_label[0] = "RIGHT_CLICK"
                                    gesture_label_until[0] = now + 0.6
                        right_start_time=None
                    if right_state and not scroll_mode and right_start_time is not None:
                        rhold = now - right_start_time
                        if rhold >= R_HOLD and ig_right.calm() and can_gesture:
                            scroll_mode=True; scroll_hist.clear(); last_gesture_ts=now
                            gesture_label[0] = "SCROLL"
                            gesture_label_until[0] = float("inf")
                    if scroll_mode:
                        scroll_hist.append(vy_dz)
                        if len(scroll_hist) >= 2:
                            dy = scroll_hist[-1] - scroll_hist[0]
                            if abs(dy) > SCROLL_MIN:
                                amount = int(-dy * scroll_gain * 100)
                                if amount != 0 and not args.safe:
                                    pyautogui.scroll(amount)
                                scroll_hist.clear()
                        if not right_state:  # released by consensus → exit scroll
                            scroll_mode=False; last_gesture_ts=now
                            gesture_label[0] = "IDLE"
                            gesture_label_until[0] = now + 0.4

                    # Keep the gesture label in sync when no transient click label is showing
                    if now >= gesture_label_until[0]:
                        if scroll_mode:
                            gesture_label[0] = "SCROLL"; gesture_label_until[0] = float("inf")
                        elif drag_mode:
                            gesture_label[0] = "DRAG"; gesture_label_until[0] = float("inf")
                        elif left_state:
                            gesture_label[0] = "PINCH_L"; gesture_label_until[0] = float("inf")
                        elif right_state:
                            gesture_label[0] = "PINCH_R"; gesture_label_until[0] = float("inf")
                        else:
                            gesture_label[0] = "IDLE"; gesture_label_until[0] = now + 0.4

                    # ======== HUD ========
                    if args.show:
                        try: draw.draw_landmarks(frame, hand, mp.solutions.hands.HAND_CONNECTIONS)
                        except Exception: pass
                        origin,u,v = hand_basis_from_landmarks(lm)
                        if handed == "Left": u = -u
                        origin01=(float(origin[0]), float(origin[1]))
                        u_end=(float(origin[0]+u[0]*0.15), float(origin[1]+u[1]*0.15))
                        v_end=(float(origin[0]+v[0]*0.15), float(origin[1]+v[1]*0.15))
                        draw_axes(frame, origin01, u_end, v_end, scale=1.0)
                        draw_point(frame, idx_s, color=(0,220,255), r=5, label="idx")
                        draw_point(frame, th_s,  color=(255,200,80), r=5, label="th")
                        draw_line(frame, idx_s, th_s, color=(0,220,255), thickness=2)

                        h, w = frame.shape[:2]; bx, by = 10, h-144
                        draw_bar(frame, bx, by,     260, 14, d_it, pinch_idx_on, pinch_idx_off, title="it")
                        draw_bar(frame, bx, by+22,  260, 14, d_mt, pinch_mid_on, pinch_mid_off, title="mt")

                        cv2.putText(frame, f"gesture: {gesture_label[0]}", (10, by-20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 1, cv2.LINE_AA)
                        if no_intent_timer[0] > 1.2:
                            cv2.putText(frame, "Hint: Re‑run --tilt_cal, or lower dz with ;  Increase speed with .",
                                        (10, by-40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,180,255), 1, cv2.LINE_AA)

                    info=[f"v~{int(math.hypot(vx,vy))} px/s | spd:{int(speed_gain)}",
                          f"L:{int(left_state)} R:{int(right_state)} drag:{int(drag_mode)} scroll:{int(scroll_mode)}",
                          f"handed:{handed or 'NA'}  SAFE:{args.safe}",
                          "N=re‑center  [/]=pinch  -/+=scroll  ,/.=speed  ;/'=deadzone  X/Y invert, S=swap, T=pure‑tilt  (tilt_bias via --tilt_bias)"]

                except Exception:
                    log_exc("per‑hand logic")
                    info=["ERROR in hand logic (see vision_log.txt)"]
            else:
                info=["HAND: NOT DETECTED",
                      "Show your hand to the camera.",
                      "Tip: run --tilt_cal for guided intent mapping."]

            if args.show:
                for i,tline in enumerate(info):
                    cv2.putText(frame, tline, (10, 22 + i*18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                cv2.imshow("Air Trackpad", frame)

            key=cv2.waitKey(1)&0xFF
            if key in (ord('q'),27): break
            elif key==ord('['):
                if pinch_idx_on is not None:
                    pinch_idx_on=max(0.005, (pinch_idx_on - 0.005))
                    pinch_idx_off=max(pinch_idx_on+0.008, (pinch_idx_off - 0.005))
                    pinch_mid_on=max(0.005, (pinch_mid_on - 0.005))
                    pinch_mid_off=max(pinch_mid_on+0.012, (pinch_mid_off - 0.005))
            elif key==ord(']'):
                if pinch_idx_on is not None:
                    pinch_idx_on=min(0.20, (pinch_idx_on + 0.005))
                    pinch_idx_off=min(0.35, (pinch_idx_off + 0.005))
                    pinch_mid_on=min(0.25, (pinch_mid_on + 0.005))
                    pinch_mid_off=min(0.45, (pinch_mid_off + 0.005))
            elif key==ord('-'):
                scroll_gain=max(50,scroll_gain-25)
            elif key==ord('='):
                scroll_gain=min(1400,scroll_gain+25)
            elif key in (ord('n'), ord('N')):
                if len(feat_hist):
                    mu = np.median(np.stack(list(feat_hist), axis=0), axis=0)
                    cfg.setdefault("intent",{}); cfg["intent"]["mu"] = [float(v) for v in mu.tolist()]
                    save_config(cfg)
            elif key == ord(','):
                intent_speed = max(1200.0, intent_speed - 120.0)
                cfg.setdefault("intent",{}); cfg["intent"]["speed"] = float(intent_speed); save_config(cfg)
            elif key == ord('.'):
                intent_speed = min(5200.0, intent_speed + 120.0)
                cfg.setdefault("intent",{}); cfg["intent"]["speed"] = float(intent_speed); save_config(cfg)
            elif key == ord(';'):
                dz_mag = max(0.08, dz_mag - 0.02)
                cfg.setdefault("intent",{}); cfg["intent"]["dz_mag"] = float(dz_mag); save_config(cfg)
            elif key == ord("'"):
                dz_mag = min(0.40, dz_mag + 0.02)
                cfg.setdefault("intent",{}); cfg["intent"]["dz_mag"] = float(dz_mag); save_config(cfg)
            elif key in (ord('x'), ord('X')):   # invert X
                inv_x = not inv_x
                print(f"[axis] invert_x = {int(inv_x)}")
                _save_axis_fix()
            elif key in (ord('y'), ord('Y')):   # invert Y
                inv_y = not inv_y
                print(f"[axis] invert_y = {int(inv_y)}")
                _save_axis_fix()
            elif key in (ord('s'), ord('S')):   # swap XY
                sw_xy = not sw_xy
                print(f"[axis] swap_xy = {int(sw_xy)}")
                _save_axis_fix()
            elif key in (ord('t'), ord('T')):   # toggle pure tilt mode
                args.pure_tilt = 0 if int(args.pure_tilt) else 1
                print(f"[feat] pure_tilt = {int(args.pure_tilt)} (roll+pitch only)")

        except Exception:
            log_exc("outer loop")

    cap.release(); cv2.destroyAllWindows()

if __name__=="__main__":
    main()
