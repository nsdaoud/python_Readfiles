#!/usr/bin/env python3
"""
liveness.py - Simple CPU-only liveness detection demo for Windows using OpenCV + MediaPipe.

Single entrypoint. Usage:
    python liveness.py --cam 0            # open camera 0 (default)
    python liveness.py --cam 1 --csv     # enable CSV logging of per-frame metrics
    python liveness.py --debug           # show more debug overlays / prints

Windows install sample:
    py -3.10 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python liveness.py --cam 0

Safety / privacy note (also at top of file):
- This demo is intended for consent-based user presence verification and research/demonstration only.
- It is NOT robust to advanced 3D masks, prosthetics, or high-quality deepfakes. Production systems should use trained
  anti-spoof models, hardware sensors (IR/depth), multi-view checks, or liveness-specific networks.
- The demo does not store images by default. If you enable saving, be mindful of privacy and consent.

Author: Senior Computer-Vision Engineer (demo)
"""

import argparse
import csv
import math
import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple, Deque

import cv2
import mediapipe as mp
import numpy as np

# -------------------------
# Config dataclasses
# -------------------------
@dataclass
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    try_backends: Tuple[int, ...] = (cv2.CAP_DSHOW, cv2.CAP_MSMF, 0)
    read_timeout_sec: float = 5.0  # give up opening camera after this


@dataclass
class ActiveConfig:
    challenge_duration: float = 6.0  # seconds to respond
    inter_challenge_pause: float = 1.0  # seconds between challenges
    ear_threshold: float = 0.21  # below -> eye considered closed; tune per camera
    ear_consec_frames: int = 3  # how many frames below threshold to count as a blink
    double_blink_max_interval: float = 1.2  # max seconds between two blinks to count as double blink
    smile_threshold: float = 0.45  # mouth ratio threshold (normalized)
    yaw_threshold: float = 0.12  # proxy threshold for head turn left/right
    max_failures_before_reject: int = 3


@dataclass
class PassiveConfig:
    weight_texture: float = 0.4
    weight_fft: float = 0.3
    weight_motion: float = 0.3
    edge_density_threshold: float = 0.06  # used to detect low texture
    hf_ratio_threshold: float = 0.2  # threshold for HF energy ratio
    motion_flat_threshold: float = 0.02  # optical flow mean small => flat


@dataclass
class FusionConfig:
    t_live: float = 0.6
    t_spoof: float = 0.35
    unsure_hold_sec: float = 1.0  # hold UNSURE before toggling to NOT LIVE to avoid flaps


@dataclass
class AppState:
    active_passed: bool = False
    active_failed_count: int = 0
    last_verdict: str = "UNSURE"
    last_verdict_time: float = field(default_factory=time.time)
    csv_writer: Optional[csv.writer] = None
    csv_file: Optional[object] = None


# -------------------------
# Utility functions
# -------------------------
def norm(v):
    return np.linalg.norm(np.array(v))


def pairwise_distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


# -------------------------
# CameraStream
# -------------------------
class CameraStream:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cap = None
        self.opened_backend = None
        self.frame_ts = None
        self.previous_frame_time = None
        self.fps = 0.0

    def open(self):
        start = time.time()
        last_exc = None
        for backend in self.cfg.try_backends:
            try:
                # Try to open with explicit backend if numeric backend provided, else fallback
                if backend == 0:
                    cap = cv2.VideoCapture(self.cfg.index)
                else:
                    cap = cv2.VideoCapture(self.cfg.index, backend)
                t0 = time.time()
                # try a few reads to ensure camera warmed up
                if not cap.isOpened():
                    cap.release()
                    raise RuntimeError(f"Camera open failed for backend {backend}")
                # set safe properties (may silently fail)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
                cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
                # read one frame to ensure working
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.release()
                    raise RuntimeError(f"Camera read failed after open for backend {backend}")
                self.cap = cap
                self.opened_backend = backend
                self.previous_frame_time = time.time()
                self.frame_ts = self.previous_frame_time
                # compute actual FPS guess
                self.fps = cap.get(cv2.CAP_PROP_FPS) or self.cfg.fps
                print(f"[CameraStream] Opened camera {self.cfg.index} with backend {backend}, "
                      f"requested {self.cfg.width}x{self.cfg.height}@{self.cfg.fps}, "
                      f"reported fps {self.fps:.1f}")
                return True
            except Exception as e:
                last_exc = e
                print(f"[CameraStream] backend {backend} failed: {e}")
                # try next backend
            if time.time() - start > self.cfg.read_timeout_sec:
                break
        print(f"[CameraStream] Failed to open camera after trying backends. Last error: {last_exc}")
        return False

    def read(self):
        if self.cap is None:
            return False, None
        ret, frame = self.cap.read()
        if not ret:
            return False, None
        # compute FPS (moving average)
        now = time.time()
        dt = now - self.previous_frame_time if self.previous_frame_time else 1 / max(self.fps, 1)
        inst_fps = 1.0 / dt if dt > 0 else 0.0
        # simple low-pass
        self.fps = 0.9 * self.fps + 0.1 * inst_fps
        self.previous_frame_time = now
        self.frame_ts = now
        return True, frame

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None


# -------------------------
# FaceTracker (MediaPipe FaceMesh)
# -------------------------
class FaceTracker:
    def __init__(self, max_num_faces=1, refine_landmarks=False):
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(static_image_mode=False,
                                               max_num_faces=max_num_faces,
                                               refine_landmarks=refine_landmarks,
                                               min_detection_confidence=0.5,
                                               min_tracking_confidence=0.5)
        self.drawing_utils = mp.solutions.drawing_utils
        self.drawing_spec = self.drawing_utils.DrawingSpec(thickness=1, circle_radius=1)

        # landmark group indices (MediaPipe)
        self.left_eye = [33, 160, 158, 133, 153, 144]
        self.right_eye = [362, 385, 387, 263, 373, 380]
        self.left_mouth = 61
        self.right_mouth = 291
        self.nose_tip = 1
        self.left_cheek = 234
        self.right_cheek = 454

    def process(self, frame_bgr):
        # returns dict with 'landmarks' normalized coords list or None if no face
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(img_rgb)
        if not results.multi_face_landmarks:
            return None
        # return the first face
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame_bgr.shape[:2]
        coords = []
        for lm in face_landmarks.landmark:
            coords.append((lm.x * w, lm.y * h, lm.z * max(w, h)))  # store as (x,y,z)
        return {"landmarks": coords, "face_landmarks": face_landmarks}

    @staticmethod
    def draw_mesh(frame, face_landmarks):
        if face_landmarks is None:
            return
        mp.solutions.drawing_utils.draw_landmarks(
            image=frame,
            landmark_list=face_landmarks,
            connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
        )


# -------------------------
# ActiveChallenge
# -------------------------
class ActiveChallenge:
    def __init__(self, cfg: ActiveConfig, tracker: FaceTracker):
        self.cfg = cfg
        self.tracker = tracker
        self.state = "idle"  # idle, waiting, success, failed
        self.current_challenge = None
        self.challenge_start = None
        self.last_challenge_time = 0.0
        self.blinks_detected_timestamps: Deque[float] = deque(maxlen=4)
        self.eye_closed_frames = 0
        # metrics for last verification
        self.last_metrics = {}

    def pick_challenge(self):
        choices = ["blink_twice", "turn_left", "turn_right", "smile"]
        # avoid immediate repeats
        choice = random.choice(choices)
        self.current_challenge = choice
        self.challenge_start = time.time()
        self.state = "waiting"
        self.last_metrics = {}
        print(f"[Active] New challenge: {choice}")

    def reset(self):
        self.state = "idle"
        self.current_challenge = None
        self.challenge_start = None
        self.blinks_detected_timestamps.clear()
        self.eye_closed_frames = 0
        self.last_metrics = {}

    def update_metrics(self, landmarks):
        """
        Update per-frame metrics: EAR, mouth_ratio, yaw_proxy.
        landmarks: list of (x,y,z)
        """
        if landmarks is None:
            return None
        lm = landmarks
        # EAR calculation
        def eye_ear(ids):
            # using six points [p1 (outer), p2 (top inner), p3 (top outer), p4 (inner), p5 (bottom outer), p6 (bottom inner)]
            # but with MediaPipe ordering we use known set: [p1, p2, p3, p4, p5, p6]
            try:
                p = [lm[i][:2] for i in ids]
                # vertical distances
                A = pairwise_distance(p[1], p[5])
                B = pairwise_distance(p[2], p[4])
                # horizontal
                C = pairwise_distance(p[0], p[3])
                ear = (A + B) / (2.0 * C) if C > 1e-6 else 0.0
                return ear
            except Exception:
                return 0.0

        left_ear = eye_ear(self.tracker.left_eye)
        right_ear = eye_ear(self.tracker.right_eye)
        ear = (left_ear + right_ear) / 2.0

        # mouth ratio (normalized by face width)
        try:
            left_m = lm[self.tracker.left_mouth][:2]
            right_m = lm[self.tracker.right_mouth][:2]
            mouth_w = pairwise_distance(left_m, right_m)
            # face width proxy
            left_face = lm[self.tracker.left_cheek][:2]
            right_face = lm[self.tracker.right_cheek][:2]
            face_w = pairwise_distance(left_face, right_face)
            mouth_ratio = mouth_w / face_w if face_w > 1e-6 else 0.0
        except Exception:
            mouth_ratio = 0.0

        # yaw proxy: normalized difference of nose-to-left vs nose-to-right distances.
        try:
            nose = lm[self.tracker.nose_tip][:2]
            left_cheek = lm[self.tracker.left_cheek][:2]
            right_cheek = lm[self.tracker.right_cheek][:2]
            d_left = pairwise_distance(nose, left_cheek)
            d_right = pairwise_distance(nose, right_cheek)
            yaw_proxy = (d_left - d_right) / (d_left + d_right + 1e-6)  # in [-1,1]
        except Exception:
            yaw_proxy = 0.0

        metrics = {"ear": ear, "mouth_ratio": mouth_ratio, "yaw": yaw_proxy}
        self.last_metrics = metrics
        return metrics

    def observe_blink(self, ear):
        """
        Call for each frame with current EAR to detect blinks with hysteresis and debounce.
        """
        is_closed = ear < self.cfg.ear_threshold
        if is_closed:
            self.eye_closed_frames += 1
        else:
            if self.eye_closed_frames >= self.cfg.ear_consec_frames:
                # detected a blink
                ts = time.time()
                self.blinks_detected_timestamps.append(ts)
                print(f"[Active] Blink detected at {ts:.2f} (ear={ear:.3f})")
            self.eye_closed_frames = 0

    def check_challenge(self, landmarks):
        """
        Evaluate current challenge; called every frame. Returns (status, info)
        status in {None, 'passed', 'failed', 'waiting'}
        """
        if self.state == "idle":
            # pick a new challenge if last one was long enough ago
            if time.time() - self.last_challenge_time > self.cfg.inter_challenge_pause:
                self.pick_challenge()
            return "waiting", {}

        if landmarks is None:
            # no face detected, still waiting until timeout
            elapsed = time.time() - (self.challenge_start or time.time())
            if elapsed > self.cfg.challenge_duration:
                self.state = "failed"
                self.last_challenge_time = time.time()
                self.current_challenge = None
                return "failed", {"reason": "no_face"}
            return "waiting", {"elapsed": elapsed}

        metrics = self.update_metrics(landmarks)
        ear = metrics["ear"]
        mouth_ratio = metrics["mouth_ratio"]
        yaw = metrics["yaw"]

        # track blinks continuously
        self.observe_blink(ear)

        elapsed = time.time() - (self.challenge_start or time.time())
        remaining = max(0.0, self.cfg.challenge_duration - elapsed)

        # check per-challenge conditions
        if self.current_challenge == "blink_twice":
            # need two blinks within double_blink_max_interval and within challenge window
            # check timestamps in deque
            blinks = list(self.blinks_detected_timestamps)
            if len(blinks) >= 2 and (blinks[-1] - blinks[-2]) <= self.cfg.double_blink_max_interval and blinks[-1] >= (self.challenge_start or 0):
                self.state = "success"
                self.last_challenge_time = time.time()
                info = {"blinks": blinks[-2:]}
                self.current_challenge = None
                return "passed", info
        elif self.current_challenge == "smile":
            if mouth_ratio >= self.cfg.smile_threshold:
                self.state = "success"
                self.last_challenge_time = time.time()
                info = {"mouth_ratio": mouth_ratio}
                self.current_challenge = None
                return "passed", info
        elif self.current_challenge == "turn_left":
            if yaw > self.cfg.yaw_threshold:  # nose closer to right cheek -> head turned left (user perspective)
                self.state = "success"
                self.last_challenge_time = time.time()
                info = {"yaw": yaw}
                self.current_challenge = None
                return "passed", info
        elif self.current_challenge == "turn_right":
            if yaw < -self.cfg.yaw_threshold:
                self.state = "success"
                self.last_challenge_time = time.time()
                info = {"yaw": yaw}
                self.current_challenge = None
                return "passed", info

        # timeout?
        if elapsed > self.cfg.challenge_duration:
            self.state = "failed"
            self.last_challenge_time = time.time()
            self.current_challenge = None
            self.blinks_detected_timestamps.clear()
            self.eye_closed_frames = 0
            return "failed", {"reason": "timeout", "elapsed": elapsed}

        return "waiting", {"elapsed": elapsed, "remaining": remaining, "metrics": metrics}


# -------------------------
# PassiveSpoofDetector
# -------------------------
class PassiveSpoofDetector:
    def __init__(self, cfg: PassiveConfig):
        self.cfg = cfg
        self.prev_gray = None
        self.prev_face_gray = None
        self.prev_time = None

    def compute_face_roi(self, frame_gray, landmarks):
        """
        Returns face ROI (x,y,w,h) and cropped face grayscale image.
        landmarks: list of (x,y,z)
        """
        h, w = frame_gray.shape[:2]
        # bounding box from landmarks
        pts = np.array([[p[0], p[1]] for p in landmarks], dtype=np.float32)
        x1 = max(0, int(np.min(pts[:, 0])))
        y1 = max(0, int(np.min(pts[:, 1])))
        x2 = min(w - 1, int(np.max(pts[:, 0])))
        y2 = min(h - 1, int(np.max(pts[:, 1])))
        # pad a bit
        pad_x = int(0.1 * (x2 - x1 + 1))
        pad_y = int(0.1 * (y2 - y1 + 1))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(w - 1, x2 + pad_x)
        y2 = min(h - 1, y2 + pad_y)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            return None, None
        face_gray = frame_gray[y1:y2, x1:x2]
        return (x1, y1, x2 - x1, y2 - y1), face_gray

    def edge_texture_score(self, face_gray):
        """
        Simple edge density / texture measure.
        Returns a score in [0,1] where higher means more natural texture (less likely printed).
        """
        if face_gray is None or face_gray.size == 0:
            return 0.5
        # equalize contrast a bit for robust edges
        img = cv2.equalizeHist(face_gray)
        # use Canny for edges
        edges = cv2.Canny(img, 100, 200)
        edge_density = edges.mean() / 255.0  # fraction of pixels that are edges
        # more edges -> higher score (less likely to be smooth print)
        # map to [0,1] with a soft cap
        score = np.clip((edge_density / max(self.cfg.edge_density_threshold, 1e-6)), 0.0, 1.0)
        return float(score)

    def hf_fft_score(self, face_gray):
        """
        High frequency ratio using FFT. Returns [0,1], higher -> more HF (likely live skin).
        Simple heuristic: compute ratio of energy above a frequency threshold to total energy.
        """
        if face_gray is None or face_gray.size == 0:
            return 0.5
        f = np.fft.fft2(face_gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        # radial mask - count frequencies outside a central low-frequency circle
        h, w = face_gray.shape[:2]
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        radius = np.hypot(Y - cy, X - cx)
        # threshold radius roughly 0.2*max
        rthr = 0.2 * max(h, w)
        hf_energy = magnitude[radius >= rthr].sum()
        total_energy = magnitude.sum() + 1e-6
        hf_ratio = float(hf_energy / total_energy)
        # map to [0,1] with some smoothing
        score = np.clip(hf_ratio / max(self.cfg.hf_ratio_threshold, 1e-6), 0.0, 1.0)
        return score

    def motion_consistency_score(self, full_gray, face_bbox):
        """
        Estimate motion inside face ROI vs surrounding. Returns [0,1], higher -> consistent natural motion.
        For static print, internal face motion very small; for replay/screen, motion may be planar (but may still move).
        We compute dense optical flow (Farneback) between prev_gray and current; compare mean magnitude in face vs background.
        """
        if self.prev_gray is None or face_bbox is None:
            # initialize prev_gray for next frame and return neutral score
            self.prev_gray = full_gray.copy()
            return 0.5

        x, y, w, h = face_bbox
        # crop with safe padding
        H, W = full_gray.shape[:2]
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)
        prev = self.prev_gray[y1:y2, x1:x2]
        curr = full_gray[y1:y2, x1:x2]

        # if cropping produced empty region, fallback neutral
        if prev is None or curr is None or prev.size == 0 or curr.size == 0:
            self.prev_gray = full_gray.copy()
            return 0.5

        # compute Farneback flow
        try:
            flow = cv2.calcOpticalFlowFarneback(prev, curr, None,
                                                pyr_scale=0.5, levels=1, winsize=15,
                                                iterations=2, poly_n=5, poly_sigma=1.2, flags=0)
        except Exception:
            # optical flow failed: fallback neutral
            self.prev_gray = full_gray.copy()
            return 0.5

        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        # compute face region within this crop coordinates:
        fx = x - x1
        fy = y - y1
        fw = w
        fh = h
        fhx1 = max(0, int(fx))
        fhy1 = max(0, int(fy))
        fhx2 = min(mag.shape[1], int(fx + fw))
        fhy2 = min(mag.shape[0], int(fy + fh))
        if fhx2 <= fhx1 or fhy2 <= fhy1:
            self.prev_gray = full_gray.copy()
            return 0.5

        face_mag = mag[fhy1:fhy2, fhx1:fhx2]
        if face_mag.size == 0:
            self.prev_gray = full_gray.copy()
            return 0.5

        face_mean = np.mean(face_mag)

        # background mask and mean
        mask = np.ones_like(mag, dtype=bool)
        mask[fhy1:fhy2, fhx1:fhx2] = False
        bg_vals = mag[mask]
        bg_mean = float(np.mean(bg_vals)) if bg_vals.size > 0 else 0.0

        # if almost no motion -> likely flat (print)
        if face_mean + bg_mean < 1e-6:
            self.prev_gray = full_gray.copy()
            return 0.0

        # if face motion is tiny -> likely flat
        if face_mean < self.cfg.motion_flat_threshold:
            self.prev_gray = full_gray.copy()
            return 0.0

        # compute ratio and map to [0,1]
        ratio = face_mean / (bg_mean + 1e-6)
        score = float(np.clip(min(ratio, 3.0) / 3.0, 0.0, 1.0))

        # update prev_gray for next frame
        self.prev_gray = full_gray.copy()
        return score

    def compute_passive_score(self, frame_bgr, landmarks):
        """
        Main entry: compute combined passive score for the current frame given landmarks.
        Returns score in [0,1] and debug dict.
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        face_bbox, face_gray = self.compute_face_roi(gray, landmarks)
        tex = self.edge_texture_score(face_gray)
        hf = self.hf_fft_score(face_gray)
        motion = self.motion_consistency_score(gray, face_bbox)

        # combine with configured weights
        w = self.cfg
        score = (w.weight_texture * tex +
                 w.weight_fft * hf +
                 w.weight_motion * motion)
        # normalize by weights sum (should be 1.0)
        score = float(np.clip(score, 0.0, 1.0))
        # update prev_face_gray
        self.prev_face_gray = face_gray.copy() if face_gray is not None else None

        debug = {"texture": tex, "hf": hf, "motion": motion, "bbox": face_bbox}
        return score, debug


# -------------------------
# LivenessEngine (fusion)
# -------------------------
class LivenessEngine:
    def __init__(self, active_cfg: ActiveConfig, passive_cfg: PassiveConfig, fuse_cfg: FusionConfig):
        self.active_cfg = active_cfg
        self.passive_cfg = passive_cfg
        self.fuse_cfg = fuse_cfg
        self.state = AppState()

    def fuse(self, active_passed: bool, active_failed_count: int, passive_score: float):
        now = time.time()
        verdict = "UNSURE"
        # Rule 1: If active passed and passive_score >= T_live -> LIVE
        if active_passed and passive_score >= self.fuse_cfg.t_live:
            verdict = "LIVE"
        # Rule 2: If passive_score <= T_spoof or repeated active failures -> NOT LIVE
        elif passive_score <= self.fuse_cfg.t_spoof or active_failed_count >= self.active_cfg.max_failures_before_reject:
            # hold a little to avoid flip-flop
            if now - self.state.last_verdict_time > self.fuse_cfg.unsure_hold_sec or self.state.last_verdict != "NOT LIVE":
                verdict = "NOT LIVE"
            else:
                verdict = self.state.last_verdict
        else:
            verdict = "UNSURE"
        # update state
        self.state.last_verdict = verdict
        self.state.last_verdict_time = now
        return verdict


# -------------------------
# Overlay drawing
# -------------------------
def draw_overlay(frame, info: dict):
    """
    info contains keys:
      - landmarks (list) or face_landmarks (mediapipe)
      - fps, active_challenge, challenge_state, challenge_remaining, metrics, passive_score, verdict
    """
    h, w = frame.shape[:2]
    # small helper
    def put(text, org, color=(255, 255, 255), scale=0.6, thickness=1):
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    # top-left HUD
    x0, y0 = 10, 20
    put(f"FPS: {info.get('fps', 0):.1f}", (x0, y0))
    put(f"Verdict: {info.get('verdict', 'UNSURE')}", (x0, y0 + 20), color=(0, 255, 0) if info.get('verdict') == "LIVE" else (0, 0, 255) if info.get('verdict') == "NOT LIVE" else (0, 255, 255))
    put(f"Passive score: {info.get('passive_score', 0.0):.2f}", (x0, y0 + 40))
    put(f"Active passed: {info.get('active_passed', False)}", (x0, y0 + 60))
    put(f"Active fails: {info.get('active_fails', 0)}", (x0, y0 + 80))

    # challenge box
    challenge = info.get("active_challenge", None)
    state = info.get("challenge_state", None)
    remaining = info.get("challenge_remaining", None)
    if challenge:
        cx, cy = int(w * 0.5), 40
        # background rectangle
        cv2.rectangle(frame, (cx - 260, cy - 28), (cx + 260, cy + 38), (0, 0, 0), -1)
        put(f"Challenge: {challenge}", (cx - 250, cy - 8), color=(255, 255, 255), scale=0.7)
        if state:
            put(f"State: {state}", (cx - 250, cy + 12), color=(200, 200, 0))
        if remaining is not None:
            put(f"Time left: {remaining:.1f}s", (cx + 20, cy + 12), color=(200, 200, 200))

    # metrics
    metrics = info.get("metrics", {})
    put(f"EAR: {metrics.get('ear', 0.0):.3f}", (x0, y0 + 110))
    put(f"Mouth ratio: {metrics.get('mouth_ratio', 0.0):.3f}", (x0, y0 + 130))
    put(f"Yaw proxy: {metrics.get('yaw', 0.0):.3f}", (x0, y0 + 150))

    # draw face landmarks if available (MediaPipe will draw mesh)
    face_landmarks = info.get("face_landmarks", None)
    if face_landmarks is not None:
        try:
            mp.solutions.drawing_utils.draw_landmarks(
                image=frame,
                landmark_list=face_landmarks,
                connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp.solutions.drawing_styles.get_default_face_mesh_tesselation_style()
            )
        except Exception:
            pass

    # passive debug bars
    ps = info.get("passive_components", {})
    # draw small bars
    bx, by = w - 220, 20
    put("Passive components:", (bx, by))
    for idx, (k, v) in enumerate(ps.items()):
        y = by + 18 + idx * 16
        # background bar
        cv2.rectangle(frame, (bx, y - 12), (bx + 180, y + 2), (60, 60, 60), -1)
        # fill
        cv2.rectangle(frame, (bx, y - 12), (bx + int(180 * float(v)), y + 2), (50, 200, 50), -1)
        put(f"{k}:{float(v):.2f}", (bx + 185, y - 10), scale=0.45, color=(220, 220, 220), thickness=1)


# -------------------------
# Main
# -------------------------
def main(argv):
    parser = argparse.ArgumentParser(description="Liveness detection demo (OpenCV + MediaPipe) - Windows friendly")
    parser.add_argument("--cam", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--csv", action="store_true", help="Dump per-frame CSV log to ./liveness_log.csv")
    parser.add_argument("--debug", action="store_true", help="Enable debug prints and overlays")
    args = parser.parse_args(argv)

    # configs
    cam_cfg = CameraConfig(index=args.cam)
    active_cfg = ActiveConfig()
    passive_cfg = PassiveConfig()
    fuse_cfg = FusionConfig()

    # init components
    cam = CameraStream(cam_cfg)
    ok = cam.open()
    if not ok:
        print("Unable to open camera. Exiting.")
        # create a fake window with message
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(img, "Cannot open camera. Check index / backend (CAP_DSHOW/CAP_MSMF).", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imshow("liveness", img)
        cv2.waitKey(5000)
        return

    tracker = FaceTracker()
    active = ActiveChallenge(active_cfg, tracker)
    passive = PassiveSpoofDetector(passive_cfg)
    liveness = LivenessEngine(active_cfg, passive_cfg, fuse_cfg)

    # CSV logging
    csv_file = None
    csv_writer = None
    if args.csv:
        csv_file = open("liveness_log.csv", "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["ts", "fps", "ear", "mouth_ratio", "yaw", "passive_score", "texture", "hf", "motion", "active_state", "active_challenge", "verdict"])
    liveness.state.csv_writer = csv_writer
    liveness.state.csv_file = csv_file

    save_count = 0
    last_save_path = None

    # main loop
    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                print("[Main] Frame read failed; trying again...")
                time.sleep(0.1)
                continue

            frame_proc = frame.copy()
            ts = cam.frame_ts or time.time()

            # process face
            f = tracker.process(frame_proc)
            landmarks = f["landmarks"] if f is not None else None
            face_landmarks = f["face_landmarks"] if f is not None else None

            # active challenge update
            challenge_status, challenge_info = active.check_challenge(landmarks)
            if challenge_status == "passed":
                print(f"[Main] Active challenge passed: {challenge_info}")
                active.reset()
                liveness.state.active_passed = True
            elif challenge_status == "failed":
                print(f"[Main] Active challenge failed: {challenge_info}")
                active.reset()
                liveness.state.active_passed = False
                liveness.state.active_failed_count += 1
            # else waiting or None: leave state as-is

            # compute passive score
            passive_score, passive_debug = passive.compute_passive_score(frame_proc, landmarks) if landmarks is not None else (0.5, {"texture": 0.5, "hf": 0.5, "motion": 0.5, "bbox": None})

            # fuse
            verdict = liveness.fuse(liveness.state.active_passed, liveness.state.active_failed_count, passive_score)

            # overlay info
            metrics = active.last_metrics if active.last_metrics is not None else {}
            overlay_info = {
                "fps": cam.fps,
                "active_challenge": active.current_challenge,
                "challenge_state": challenge_status,
                "challenge_remaining": challenge_info.get("remaining") if isinstance(challenge_info, dict) else None,
                "metrics": metrics,
                "passive_score": passive_score,
                "passive_components": {"texture": passive_debug.get("texture", 0.0), "hf": passive_debug.get("hf", 0.0), "motion": passive_debug.get("motion", 0.0)},
                "active_passed": liveness.state.active_passed,
                "active_fails": liveness.state.active_failed_count,
                "face_landmarks": face_landmarks,
                "verdict": verdict
            }
            draw_overlay(frame_proc, overlay_info)

            # show window
            cv2.imshow("liveness", frame_proc)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("[Main] Quit requested")
                break
            elif key == ord("r"):
                print("[Main] Reset requested")
                active.reset()
                liveness.state.active_passed = False
                liveness.state.active_failed_count = 0
            elif key == ord("s"):
                # save debug frame
                fname = f"liveness_debug_{save_count:03d}.jpg"
                cv2.imwrite(fname, frame_proc)
                save_count += 1
                last_save_path = os.path.abspath(fname)
                print(f"[Main] Saved debug frame: {last_save_path}")

            # CSV logging per frame
            if csv_writer:
                ear = metrics.get("ear", 0.0)
                mouth_ratio = metrics.get("mouth_ratio", 0.0)
                yaw = metrics.get("yaw", 0.0)
                csv_writer.writerow([f"{ts:.3f}", f"{cam.fps:.2f}", f"{ear:.4f}", f"{mouth_ratio:.4f}", f"{yaw:.4f}",
                                     f"{passive_score:.4f}", f"{passive_debug.get('texture', 0.0):.4f}", f"{passive_debug.get('hf', 0.0):.4f}",
                                     f"{passive_debug.get('motion', 0.0):.4f}", challenge_status, active.current_challenge or "", verdict])

    except KeyboardInterrupt:
        print("[Main] Keyboard interrupt - exiting")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        if csv_file:
            csv_file.close()
            print(f"[Main] CSV log saved to liveness_log.csv")
        if last_save_path:
            print(f"[Main] Last saved debug frame: {last_save_path}")


if __name__ == "__main__":
    main(sys.argv[1:])