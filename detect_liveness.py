import os
import cv2
import time
import math
import csv
import argparse
import random
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, List

import numpy as np
import mediapipe as mp


# ============================================================
# SAFETY / PRIVACY NOTE
# Intended for consent-based user presence verification.
# Not robust to advanced 3D masks or high-quality deepfakes.
# Production systems should use trained anti-spoof models,
# multi-sensor signals, and defense-in-depth.
# Do not store images by default; be privacy mindful.
# ============================================================


# -----------------------------
# Utility
# -----------------------------
def clamp01(x: float) -> float:
    return float(max(0.0, min(1.0, x)))


def put_text(img, text, org, scale=0.6, color=(255, 255, 255), thickness=2, bg=True):
    if bg:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x, y = org
        cv2.rectangle(img, (x - 4, y - th - 6), (x + tw + 4, y + 6), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# -----------------------------
# Configs & Results
# -----------------------------
@dataclass
class CameraConfig:
    cam_index: int = 0
    backend: str = "dshow"  # dshow | msmf | any
    width: int = 1280
    height: int = 720
    fps: int = 30


@dataclass
class FaceTrackerConfig:
    max_num_faces: int = 1
    refine_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class ActiveChallengeConfig:
    challenge_seconds: float = 6.0
    cooldown_seconds: float = 1.0
    max_failures: int = 3

    # Blink detection (EAR thresholds + hysteresis)
    ear_close_thresh: float = 0.19
    ear_open_thresh: float = 0.23
    blink_min_frames: int = 2
    blink_debounce_frames: int = 8

    # Yaw proxy thresholds (relative to baseline)
    yaw_left_thresh: float = -0.18
    yaw_right_thresh: float = 0.18

    # Smile metric thresholds (relative increase)
    smile_gain_thresh: float = 0.18

    baseline_warmup_frames: int = 20


@dataclass
class PassiveConfig:
    # Score fusion weights (sum doesn't have to be 1; we normalize)
    w_texture: float = 0.40
    w_moire: float = 0.30
    w_motion: float = 0.30

    # Motion / flow params
    flow_win: int = 15

    # Face ROI margins
    face_pad: float = 0.25


@dataclass
class FusionConfig:
    T_live: float = 0.60
    T_spoof: float = 0.35
    unsure_grace_frames: int = 10
    active_failure_notlive: int = 3
    live_hold_seconds: float = 2.0


@dataclass
class FaceTrackResult:
    ok: bool
    bbox: Optional[Tuple[int, int, int, int]] = None  # x,y,w,h
    landmarks_px: Optional[np.ndarray] = None  # (N,2) in pixels
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class ActiveResult:
    challenge: str = "..."
    active_passed: bool = False
    failures: int = 0
    time_left: float = 0.0
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class PassiveResult:
    passive_score: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class LivenessResult:
    verdict: str = "UNSURE"  # LIVE / NOT LIVE / UNSURE
    active: ActiveResult = field(default_factory=ActiveResult)
    passive: PassiveResult = field(default_factory=PassiveResult)


# ============================================================
# CameraStream
# ============================================================
class CameraStream:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cap = None
        self.backend_used = None
        self.last_time = time.time()
        self.fps = 0.0
        self.frame_count = 0
        self._open_camera()

    def _backend_flag(self) -> int:
        b = self.cfg.backend.lower()
        if b == "dshow":
            return cv2.CAP_DSHOW
        if b == "msmf":
            return cv2.CAP_MSMF
        return 0  # default / any

    def _try_open(self, index: int, backend_flag: int) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(index, backend_flag) if backend_flag != 0 else cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return None

        # Try set props (some webcams ignore these)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        return cap

    def _open_camera(self):
        idx = self.cfg.cam_index

        # Robust opener: DSHOW -> MSMF -> default (unless user forced)
        backends = []
        if self.cfg.backend.lower() == "dshow":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, 0]
        elif self.cfg.backend.lower() == "msmf":
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, 0]
        else:
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, 0]

        for bflag in backends:
            cap = self._try_open(idx, bflag)
            if cap is not None:
                self.cap = cap
                self.backend_used = "DSHOW" if bflag == cv2.CAP_DSHOW else ("MSMF" if bflag == cv2.CAP_MSMF else "ANY")
                print(f"[CameraStream] Opened camera index={idx} backend={self.backend_used}")
                return

        self.cap = None
        self.backend_used = None
        print(f"[CameraStream] FAILED to open camera index={idx}. Try --cam 1 or --backend msmf/dshow.")

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.cap is None:
            return False, None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None

        # FPS calc
        self.frame_count += 1
        now = time.time()
        dt = now - self.last_time
        if dt >= 0.5:
            self.fps = self.frame_count / dt
            self.frame_count = 0
            self.last_time = now
        return True, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# ============================================================
# FaceTracker (MediaPipe FaceMesh)
# ============================================================
class FaceTracker:
    # Landmark indices used:
    # Eyes: left [33,133,159,158,145,144], right [362,263,386,385,374,373]
    # Mouth: corners [61,291], inner lips [13,14]
    # Yaw: nose tip [1], cheeks [234,454]
    EYE_LEFT = dict(outer=33, inner=133, up1=159, up2=158, lo1=145, lo2=144)
    EYE_RIGHT = dict(outer=362, inner=263, up1=386, up2=385, lo1=374, lo2=373)
    MOUTH = dict(left=61, right=291, up=13, lo=14)
    YAW = dict(nose=1, cheek_l=234, cheek_r=454)

    def __init__(self, cfg: FaceTrackerConfig):
        self.cfg = cfg
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=cfg.max_num_faces,
            refine_landmarks=cfg.refine_landmarks,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )

    def close(self):
        self.mesh.close()

    def _to_px(self, lm, w, h) -> Tuple[float, float]:
        return float(lm.x * w), float(lm.y * h)

    def _bbox_from_landmarks(self, pts: np.ndarray, pad: float, w: int, h: int) -> Tuple[int, int, int, int]:
        x0 = np.min(pts[:, 0])
        y0 = np.min(pts[:, 1])
        x1 = np.max(pts[:, 0])
        y1 = np.max(pts[:, 1])

        bw = x1 - x0
        bh = y1 - y0
        x0 -= pad * bw
        y0 -= pad * bh
        x1 += pad * bw
        y1 += pad * bh

        x0i = int(max(0, math.floor(x0)))
        y0i = int(max(0, math.floor(y0)))
        x1i = int(min(w - 1, math.ceil(x1)))
        y1i = int(min(h - 1, math.ceil(y1)))
        return x0i, y0i, max(1, x1i - x0i), max(1, y1i - y0i)

    def track(self, frame_bgr: np.ndarray, face_pad: float = 0.25) -> FaceTrackResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        out = self.mesh.process(rgb)
        rgb.flags.writeable = True

        if not out.multi_face_landmarks:
            return FaceTrackResult(ok=False)

        face_lms = out.multi_face_landmarks[0].landmark
        pts = np.array([self._to_px(lm, w, h) for lm in face_lms], dtype=np.float32)

        bbox = self._bbox_from_landmarks(pts, pad=face_pad, w=w, h=h)
        metrics = {}
        return FaceTrackResult(ok=True, bbox=bbox, landmarks_px=pts, metrics=metrics)


# ============================================================
# ActiveChallenge
# ============================================================
class ActiveChallenge:
    CHALLENGES = ("blink_twice", "turn_left", "turn_right", "smile")

    def __init__(self, cfg: ActiveChallengeConfig):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.active_passed = False
        self.failures = 0
        self.current = None
        self.started_at = 0.0
        self.deadline = 0.0
        self.cooldown_until = 0.0

        # Blink state
        self._blink_count = 0
        self._blink_in_progress = False
        self._blink_closed_frames = 0
        self._blink_debounce = 0

        # Baselines
        self._baseline_frames = 0
        self._ear_base = None
        self._yaw_base = None
        self._smile_base = None

        self._last_metrics = {}

        self._issue_new_challenge(force=True)

    def _issue_new_challenge(self, force=False):
        now = time.time()
        if not force and now < self.cooldown_until:
            return
        self.current = random.choice(self.CHALLENGES)
        self.started_at = now
        self.deadline = now + self.cfg.challenge_seconds
        self.cooldown_until = now + self.cfg.challenge_seconds + self.cfg.cooldown_seconds

        # reset per-challenge trackers
        self._blink_count = 0
        self._blink_in_progress = False
        self._blink_closed_frames = 0
        self._blink_debounce = 0

        print(f"[ActiveChallenge] New challenge: {self.current}")

    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _ear(self, pts: np.ndarray) -> Tuple[float, float, float]:
        # returns (ear_left, ear_right, ear_avg)
        def ear_for(eye_idx):
            p_outer = pts[eye_idx["outer"]]
            p_inner = pts[eye_idx["inner"]]
            p_up1 = pts[eye_idx["up1"]]
            p_up2 = pts[eye_idx["up2"]]
            p_lo1 = pts[eye_idx["lo1"]]
            p_lo2 = pts[eye_idx["lo2"]]
            v1 = self._dist(p_up1, p_lo1)
            v2 = self._dist(p_up2, p_lo2)
            h = self._dist(p_outer, p_inner)
            return (v1 + v2) / (2.0 * h + 1e-6)

        el = ear_for(FaceTracker.EYE_LEFT)
        er = ear_for(FaceTracker.EYE_RIGHT)
        ea = 0.5 * (el + er)
        return el, er, ea

    def _yaw_proxy(self, pts: np.ndarray) -> float:
        nose = pts[FaceTracker.YAW["nose"]]
        cl = pts[FaceTracker.YAW["cheek_l"]]
        cr = pts[FaceTracker.YAW["cheek_r"]]

        dl = abs(nose[0] - cl[0])
        dr = abs(cr[0] - nose[0])
        # Positive => turned left? depends on geometry; we define:
        # yaw_proxy = (dr - dl)/(dr+dl)
        return float((dr - dl) / (dr + dl + 1e-6))

    def _smile_metric(self, pts: np.ndarray) -> float:
        ml = pts[FaceTracker.MOUTH["left"]]
        mr = pts[FaceTracker.MOUTH["right"]]
        mu = pts[FaceTracker.MOUTH["up"]]
        md = pts[FaceTracker.MOUTH["lo"]]
        corner = self._dist(ml, mr)
        open_ = self._dist(mu, md)
        return float(corner / (open_ + 1e-6))

    def _update_baselines(self, ear_avg: float, yaw: float, smile: float):
        # Warmup baselines for stability (helps different face sizes / camera distances)
        if self._baseline_frames < self.cfg.baseline_warmup_frames:
            self._baseline_frames += 1
            if self._ear_base is None:
                self._ear_base = ear_avg
                self._yaw_base = yaw
                self._smile_base = smile
            else:
                a = 0.1
                self._ear_base = (1 - a) * self._ear_base + a * ear_avg
                self._yaw_base = (1 - a) * self._yaw_base + a * yaw
                self._smile_base = (1 - a) * self._smile_base + a * smile

    def _check_blink_twice(self, ear_avg: float) -> bool:
        # Hysteresis + debounce: detect transitions open->closed->open
        if self._blink_debounce > 0:
            self._blink_debounce -= 1

        if not self._blink_in_progress:
            # consider starting blink
            if ear_avg < self.cfg.ear_close_thresh and self._blink_debounce == 0:
                self._blink_in_progress = True
                self._blink_closed_frames = 1
        else:
            if ear_avg < self.cfg.ear_close_thresh:
                self._blink_closed_frames += 1
            # blink ends when eyes open again above open threshold
            if ear_avg > self.cfg.ear_open_thresh:
                if self._blink_closed_frames >= self.cfg.blink_min_frames:
                    self._blink_count += 1
                    self._blink_debounce = self.cfg.blink_debounce_frames
                    print(f"[ActiveChallenge] Blink detected. count={self._blink_count}")
                self._blink_in_progress = False
                self._blink_closed_frames = 0

        return self._blink_count >= 2

    def _check_turn_left(self, yaw_rel: float) -> bool:
        return yaw_rel <= self.cfg.yaw_left_thresh

    def _check_turn_right(self, yaw_rel: float) -> bool:
        return yaw_rel >= self.cfg.yaw_right_thresh

    def _check_smile(self, smile_rel: float) -> bool:
        return smile_rel >= self.cfg.smile_gain_thresh

    def update(self, face_ok: bool, landmarks_px: Optional[np.ndarray]) -> ActiveResult:
        now = time.time()

        # If already passed, keep it
        if self.active_passed:
            return ActiveResult(
                challenge=self._pretty(self.current),
                active_passed=True,
                failures=self.failures,
                time_left=max(0.0, self.deadline - now),
                metrics=self._last_metrics.copy(),
            )

        # If no face, don't fail immediately; just keep UNSURE state
        if not face_ok or landmarks_px is None:
            self._last_metrics = {}
            # expire challenge if time runs out (counts as failure)
            if now > self.deadline:
                self.failures += 1
                print(f"[ActiveChallenge] Failed (no face / timeout). failures={self.failures}")
                self._issue_new_challenge()
            return ActiveResult(
                challenge=self._pretty(self.current),
                active_passed=False,
                failures=self.failures,
                time_left=max(0.0, self.deadline - now),
                metrics=self._last_metrics.copy(),
            )

        # Compute metrics
        ear_l, ear_r, ear_avg = self._ear(landmarks_px)
        yaw = self._yaw_proxy(landmarks_px)
        smile = self._smile_metric(landmarks_px)

        # Update baselines (during warmup we still run challenges, but baselines stabilize quickly)
        self._update_baselines(ear_avg, yaw, smile)

        ear_base = self._ear_base if self._ear_base is not None else ear_avg
        yaw_base = self._yaw_base if self._yaw_base is not None else yaw
        smile_base = self._smile_base if self._smile_base is not None else smile

        yaw_rel = yaw - yaw_base
        smile_rel = (smile - smile_base) / (abs(smile_base) + 1e-6)

        self._last_metrics = {
            "ear": float(ear_avg),
            "yaw_rel": float(yaw_rel),
            "smile_rel": float(smile_rel),
            "blink_count": float(self._blink_count),
            "baseline_frames": float(self._baseline_frames),
        }

        # Check current challenge
        passed = False
        if self.current == "blink_twice":
            passed = self._check_blink_twice(ear_avg)
        elif self.current == "turn_left":
            passed = self._check_turn_left(yaw_rel)
        elif self.current == "turn_right":
            passed = self._check_turn_right(yaw_rel)
        elif self.current == "smile":
            passed = self._check_smile(smile_rel)

        if passed:
            self.active_passed = True
            print(f"[ActiveChallenge] PASSED: {self.current}")
        else:
            if now > self.deadline:
                self.failures += 1
                print(f"[ActiveChallenge] Failed (timeout). failures={self.failures}")
                self._issue_new_challenge()

        return ActiveResult(
            challenge=self._pretty(self.current),
            active_passed=self.active_passed,
            failures=self.failures,
            time_left=max(0.0, self.deadline - now),
            metrics=self._last_metrics.copy(),
        )

    @staticmethod
    def _pretty(ch: str) -> str:
        if ch == "blink_twice":
            return "Blink twice"
        if ch == "turn_left":
            return "Turn head LEFT"
        if ch == "turn_right":
            return "Turn head RIGHT"
        if ch == "smile":
            return "Smile"
        return ch


# ============================================================
# PassiveSpoofDetector (no training)
# ============================================================
class PassiveSpoofDetector:
    """
    Passive heuristics (no training). Returns score in [0..1].

    Components (each normalized to ~[0..1], then weighted):
    1) Texture / print cue:
       - edge density + local variance in grayscale face ROI.
       - Many print attacks show flatter micro-texture, but this is NOT reliable.
    2) Replay / screen cue:
       - high-frequency energy ratio from FFT magnitude.
       - Screens can introduce moiré and strong periodic patterns; also unreliable.
    3) Motion consistency:
       - optical flow magnitude inside face vs ring outside.
       - Planar replays may show odd uniform motion; also can fail with still users.

    Limitations:
    - Can be fooled by high-quality replays, lighting changes, makeup, etc.
    - Treat as a "weak" signal to complement active liveness.
    """

    def __init__(self, cfg: PassiveConfig):
        self.cfg = cfg
        self.prev_gray = None
        self.prev_face_bbox = None

    def reset(self):
        self.prev_gray = None
        self.prev_face_bbox = None

    @staticmethod
    def _crop_safe(img, bbox):
        x, y, w, h = bbox
        h_img, w_img = img.shape[:2]
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)
        if x1 <= x0 or y1 <= y0:
            return None
        return img[y0:y1, x0:x1].copy()

    @staticmethod
    def _norm01_from_range(x, lo, hi):
        return clamp01((x - lo) / (hi - lo + 1e-6))

    def _texture_score(self, gray_face: np.ndarray) -> float:
        # Edge density + variance as a crude "skin micro-texture" proxy.
        # Real skin often has richer local contrast than printed paper, but lighting dominates.
        blur = cv2.GaussianBlur(gray_face, (3, 3), 0)
        edges = cv2.Canny(blur, 60, 120)
        edge_density = float(np.mean(edges > 0))

        var = float(np.var(gray_face))

        # Normalize with rough ranges; tune as needed per camera.
        s_edge = self._norm01_from_range(edge_density, 0.02, 0.10)
        s_var = self._norm01_from_range(var, 150.0, 900.0)

        return clamp01(0.5 * s_edge + 0.5 * s_var)

    def _moire_score(self, gray_face: np.ndarray) -> float:
        # FFT high-frequency energy ratio. Some screens produce strong HF/moire patterns.
        # But facial hair / sharp lighting can also increase HF.
        f = np.fft.fft2(gray_face.astype(np.float32))
        fshift = np.fft.fftshift(f)
        mag = np.log1p(np.abs(fshift))

        h, w = mag.shape
        cy, cx = h // 2, w // 2
        r0 = int(min(h, w) * 0.08)  # low freq radius
        r1 = int(min(h, w) * 0.35)  # high freq start

        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)

        low = mag[dist <= r0]
        high = mag[dist >= r1]

        low_e = float(np.mean(low))
        high_e = float(np.mean(high))
        ratio = high_e / (low_e + 1e-6)

        # If ratio is too high, could be screen/moire OR just sharp image.
        # We map moderate ratios to "good" and very high to "suspicious".
        # Here: score high if ratio within typical natural range.
        # Tune ranges per camera.
        # Natural-ish ratio ~ [0.65..1.25], very high >1.6 suspicious.
        if ratio <= 1.25:
            return self._norm01_from_range(ratio, 0.55, 1.25)
        else:
            # penalize very high ratios
            return clamp01(1.0 - self._norm01_from_range(ratio, 1.25, 1.90))

    def _motion_score(self, gray: np.ndarray, bbox) -> float:
        # Compare optical flow magnitude inside face ROI vs surrounding ring.
        if self.prev_gray is None:
            self.prev_gray = gray
            self.prev_face_bbox = bbox
            return 0.5  # neutral on first frame

        x, y, w, h = bbox
        h_img, w_img = gray.shape[:2]

        # compute dense optical flow on full frame (small win sizes; CPU OK for 720p)
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray,
            None,
            pyr_scale=0.5, levels=2, winsize=self.cfg.flow_win,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # Face region
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)
        if x1 <= x0 or y1 <= y0:
            self.prev_gray = gray
            self.prev_face_bbox = bbox
            return 0.5

        face_mag = mag[y0:y1, x0:x1]
        face_mean = float(np.mean(face_mag))
        face_std = float(np.std(face_mag))

        # Ring region: expanded bbox minus face bbox
        pad = 0.30
        rx0 = int(max(0, x - pad * w))
        ry0 = int(max(0, y - pad * h))
        rx1 = int(min(w_img, x + w + pad * w))
        ry1 = int(min(h_img, y + h + pad * h))

        ring = mag[ry0:ry1, rx0:rx1].copy()
        # zero out face area to isolate surroundings
        fx0 = x0 - rx0
        fy0 = y0 - ry0
        fx1 = fx0 + (x1 - x0)
        fy1 = fy0 + (y1 - y0)
        ring[fy0:fy1, fx0:fx1] = 0.0

        ring_vals = ring[ring > 0]
        if ring_vals.size < 50:
            ring_mean = 0.0
            ring_std = 0.0
        else:
            ring_mean = float(np.mean(ring_vals))
            ring_std = float(np.std(ring_vals))

        # Heuristic: real 3D face + background tends to have some differential motion patterns.
        # Replays can show more uniform planar motion between face and surround (depending).
        # We score higher when face motion is not unnaturally "flat" and not identical to ring.
        diff_mean = abs(face_mean - ring_mean)
        diff_std = abs(face_std - ring_std)

        s1 = self._norm01_from_range(diff_mean, 0.05, 0.60)
        s2 = self._norm01_from_range(diff_std, 0.02, 0.40)

        score = clamp01(0.6 * s1 + 0.4 * s2)

        self.prev_gray = gray
        self.prev_face_bbox = bbox
        return score

    def compute(self, frame_bgr: np.ndarray, face_bbox: Optional[Tuple[int, int, int, int]]) -> PassiveResult:
        if face_bbox is None:
            return PassiveResult(passive_score=0.0, components={"texture": 0.0, "moire": 0.0, "motion": 0.0})

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        face = self._crop_safe(gray, face_bbox)
        if face is None or face.size < 64 * 64:
            return PassiveResult(passive_score=0.0, components={"texture": 0.0, "moire": 0.0, "motion": 0.0})

        # Standardize ROI size a bit for stable heuristics
        face_rs = cv2.resize(face, (160, 160), interpolation=cv2.INTER_AREA)

        texture = self._texture_score(face_rs)
        moire = self._moire_score(face_rs)
        motion = self._motion_score(gray, face_bbox)

        wsum = self.cfg.w_texture + self.cfg.w_moire + self.cfg.w_motion + 1e-6
        score = (self.cfg.w_texture * texture + self.cfg.w_moire * moire + self.cfg.w_motion * motion) / wsum
        score = clamp01(score)

        return PassiveResult(passive_score=score, components={"texture": texture, "moire": moire, "motion": motion})


# ============================================================
# LivenessEngine (fusion)
# ============================================================
class LivenessEngine:
    def __init__(self, active: ActiveChallenge, passive: PassiveSpoofDetector, fcfg: FusionConfig):
        self.active = active
        self.passive = passive
        self.fcfg = fcfg
        self._live_until = 0.0

    def reset(self):
        self.active.reset()
        self.passive.reset()
        self._live_until = 0.0

    def fuse(self, active_res: ActiveResult, passive_res: PassiveResult) -> str:
        now = time.time()

        # Hold LIVE verdict briefly to reduce flicker
        if now < self._live_until:
            return "LIVE"

        # Hard NOT LIVE rules
        if active_res.failures >= self.fcfg.active_failure_notlive:
            return "NOT LIVE"
        if passive_res.passive_score <= self.fcfg.T_spoof and active_res.failures > 0:
            # if passive is very low and we've already struggled with active challenges
            return "NOT LIVE"
        if passive_res.passive_score <= self.fcfg.T_spoof and active_res.active_passed is False and active_res.time_left < 0.5:
            return "NOT LIVE"

        # LIVE rule
        if active_res.active_passed and passive_res.passive_score >= self.fcfg.T_live:
            self._live_until = now + self.fcfg.live_hold_seconds
            return "LIVE"

        # Otherwise unsure
        return "UNSURE"


# ============================================================
# Main demo app
# ============================================================
def parse_args():
    p = argparse.ArgumentParser("Webcam liveness demo (OpenCV + MediaPipe, CPU)")
    p.add_argument("--cam", type=int, default=0, help="camera index (0/1/2...)")
    p.add_argument("--backend", type=str, default="dshow", choices=["dshow", "msmf", "any"], help="camera backend preference")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--csv", action="store_true", help="write per-frame metrics CSV")
    p.add_argument("--debug", action="store_true", help="show extra debug overlays/windows")
    return p.parse_args()


def draw_overlay(frame, face_res: FaceTrackResult, live_res: LivenessResult, fps: float, backend_used: Optional[str], debug: bool):
    h, w = frame.shape[:2]

    # Camera / system info
    put_text(frame, f"FPS: {fps:.1f}  Backend: {backend_used or 'N/A'}", (10, 24), scale=0.6)

    # Face bbox
    if face_res.ok and face_res.bbox is not None:
        x, y, bw, bh = face_res.bbox
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

    # Draw a few mesh points (optional)
    if debug and face_res.ok and face_res.landmarks_px is not None:
        for idx in [1, 33, 133, 362, 263, 61, 291, 234, 454, 13, 14]:
            p = face_res.landmarks_px[idx].astype(int)
            cv2.circle(frame, (p[0], p[1]), 2, (255, 255, 0), -1)

    # Active status
    ar = live_res.active
    pr = live_res.passive

    y0 = 60
    put_text(frame, f"Challenge: {ar.challenge}  (time left: {ar.time_left:.1f}s)", (10, y0), scale=0.65)
    y0 += 28
    put_text(frame, f"Active passed: {ar.active_passed}   failures: {ar.failures}", (10, y0), scale=0.65)

    # Metrics
    y0 += 28
    ear = ar.metrics.get("ear", float("nan"))
    yaw_rel = ar.metrics.get("yaw_rel", float("nan"))
    smile_rel = ar.metrics.get("smile_rel", float("nan"))
    blink_count = ar.metrics.get("blink_count", float("nan"))
    put_text(frame, f"EAR: {ear:.3f}  yaw_rel: {yaw_rel:+.3f}  smile_rel: {smile_rel:+.3f}  blink_count: {blink_count:.0f}",
             (10, y0), scale=0.55)

    # Passive
    y0 += 28
    put_text(frame, f"Passive score: {pr.passive_score:.2f}  (tex {pr.components.get('texture',0):.2f}, "
                    f"moire {pr.components.get('moire',0):.2f}, motion {pr.components.get('motion',0):.2f})",
             (10, y0), scale=0.55)

    # Verdict
    verdict = live_res.verdict
    vcolor = (0, 255, 0) if verdict == "LIVE" else ((0, 0, 255) if verdict == "NOT LIVE" else (0, 255, 255))
    put_text(frame, f"VERDICT: {verdict}", (10, h - 20), scale=0.9, color=vcolor)

    # Controls help
    put_text(frame, "Keys: q=quit  r=reset  s=save_debug_frame", (w - 520, 24), scale=0.55)


def main():
    args = parse_args()

    cam_cfg = CameraConfig(
        cam_index=args.cam,
        backend=args.backend,
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    face_cfg = FaceTrackerConfig()
    active_cfg = ActiveChallengeConfig()
    passive_cfg = PassiveConfig()
    fusion_cfg = FusionConfig()

    cam = CameraStream(cam_cfg)
    face = FaceTracker(face_cfg)
    active = ActiveChallenge(active_cfg)
    passive = PassiveSpoofDetector(passive_cfg)
    engine = LivenessEngine(active, passive, fusion_cfg)

    # CSV logging
    csv_fp = None
    csv_writer = None
    if args.csv:
        ensure_dir("logs")
        csv_path = os.path.join("logs", f"liveness_{int(time.time())}.csv")
        csv_fp = open(csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_fp)
        csv_writer.writerow([
            "ts", "fps", "face_ok",
            "challenge", "active_passed", "failures", "time_left",
            "ear", "yaw_rel", "smile_rel", "blink_count",
            "passive_score", "texture", "moire", "motion",
            "verdict"
        ])
        print(f"[CSV] Writing: {csv_path}")

    ensure_dir("debug_frames")

    win = "Liveness Demo (q=quit, r=reset, s=save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                # Show error overlay (blank frame)
                blank = np.zeros((cam_cfg.height, cam_cfg.width, 3), dtype=np.uint8)
                put_text(blank, "ERROR: Cannot read from camera.", (30, 80), scale=1.0, color=(0, 0, 255))
                put_text(blank, "Try: --cam 1   or   --backend msmf/dshow", (30, 130), scale=0.75, color=(0, 255, 255))
                cv2.imshow(win, blank)
                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'):
                    break
                if key == ord('r'):
                    engine.reset()
                continue

            # Improve low-light stability a bit (mild gamma-like lift)
            # (This is a demo; for production you'd do adaptive exposure control.)
            frame_disp = frame.copy()
            if np.mean(frame_disp) < 60:
                frame_disp = cv2.convertScaleAbs(frame_disp, alpha=1.15, beta=10)

            # Face tracking
            face_res = face.track(frame_disp, face_pad=passive_cfg.face_pad)

            # Active update
            active_res = active.update(face_res.ok, face_res.landmarks_px)

            # Passive compute (only if face bbox available)
            passive_res = passive.compute(frame_disp, face_res.bbox if face_res.ok else None)

            verdict = engine.fuse(active_res, passive_res)

            live_res = LivenessResult(
                verdict=verdict,
                active=active_res,
                passive=passive_res,
            )

            # Draw overlay
            draw_overlay(frame_disp, face_res, live_res, cam.fps, cam.backend_used, args.debug)

            # Optional debug windows
            if args.debug and face_res.ok and face_res.bbox is not None:
                gray = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2GRAY)
                x, y, w, h = face_res.bbox
                roi = gray[y:y+h, x:x+w]
                if roi.size > 0:
                    roi_rs = cv2.resize(roi, (240, 240), interpolation=cv2.INTER_AREA)
                    edges = cv2.Canny(cv2.GaussianBlur(roi_rs, (3, 3), 0), 60, 120)
                    cv2.imshow("debug_face_roi", roi_rs)
                    cv2.imshow("debug_edges", edges)

            # CSV log
            if csv_writer is not None:
                m = active_res.metrics
                csv_writer.writerow([
                    time.time(), cam.fps, int(face_res.ok),
                    active_res.challenge, int(active_res.active_passed), active_res.failures, active_res.time_left,
                    m.get("ear", ""), m.get("yaw_rel", ""), m.get("smile_rel", ""), m.get("blink_count", ""),
                    passive_res.passive_score,
                    passive_res.components.get("texture", ""),
                    passive_res.components.get("moire", ""),
                    passive_res.components.get("motion", ""),
                    verdict
                ])

            cv2.imshow(win, frame_disp)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('r'):
                print("[User] Reset requested.")
                engine.reset()
            elif key == ord('s'):
                # Save a debug frame (no face crops stored separately by default)
                ts = int(time.time())
                out_path = os.path.join("debug_frames", f"frame_{ts}.png")
                cv2.imwrite(out_path, frame_disp)
                print(f"[Debug] Saved frame: {out_path}")

    finally:
        cam.release()
        face.close()
        if csv_fp is not None:
            csv_fp.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
