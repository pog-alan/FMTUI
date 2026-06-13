"""Perception front-ends. All yield Kinematics (the common currency).

  SyntheticGaitSource : procedural gait, zero hardware -> the loop runs and is
                        testable headless / in CI.
  WebcamPoseSource    : live camera -> MediaPipe Pose -> Kinematics (real demo).
                        Guarded import so the package works without mediapipe/cv2.
"""
from __future__ import annotations
import os, time
import numpy as np
from .bus import PoseFrame, Kinematics
from .kinematics import pose_to_kinematics

_DEFAULT_POSE_MODEL = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), os.pardir, "data", "pose_landmarker_lite.task")


class OneEuroFilter:
    """Vectorised One-Euro filter (Casiez et al. 2012) for landmark de-jitter:
    heavy smoothing when still, low lag when moving. State is per-element.
      mincutoff: lower => smoother (more lag) at low speed
      beta:      higher => snappier on fast motion (less lag)"""
    def __init__(self, mincutoff=0.5, beta=0.5, dcutoff=1.0):
        self.mincutoff, self.beta, self.dcutoff = mincutoff, beta, dcutoff
        self._x = None; self._dx = None; self._t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, np.float64)
        if self._x is None:
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x.astype(np.float32)
        dt = max(t - self._t, 1e-3); self._t = t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.dcutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.mincutoff + self.beta * np.abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        return self._x.astype(np.float32)


class SyntheticGaitSource:
    """Procedural sagittal gait with a scripted mode schedule, ~fps Hz."""
    MODES = [1, 4, 1, 5, 1]          # LW, StairAsc, LW, StairDesc, LW
    SEG = 4.0                        # seconds per scripted mode

    def __init__(self, fps=30, cadence_hz=0.9, realtime=False,
                 amp_jitter=0.0, noise_std=0.0, seed=None):
        self.fps = fps; self.cad = cadence_hz; self.realtime = realtime
        self.noise_std = noise_std
        self.t = 0.0; self._t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        # per-instance gait "personality": cadence + amplitude scale + phase offset
        if amp_jitter:
            self.cad *= float(1 + rng.normal(0, amp_jitter))
            self._ascale = float(1 + rng.normal(0, amp_jitter))
            self._poff = float(rng.uniform(0, 2 * np.pi))
        else:
            self._ascale = 1.0; self._poff = 0.0
        self._rng = rng

    def _mode_at(self, t):
        return self.MODES[int(t // self.SEG) % len(self.MODES)]

    def read(self) -> Kinematics | None:
        if self.realtime:
            while time.perf_counter() - self._t0 < self.t:
                time.sleep(0.001)
        t = self.t; self.t += 1.0 / self.fps
        mode = self._mode_at(t)
        ph = 2 * np.pi * self.cad * t + self._poff
        phs = [ph, ph + np.pi]                       # legs antiphase
        a = self._ascale
        amp_hip = {1: 0.5, 4: 0.8, 5: 0.6}.get(mode, 0.5) * a
        amp_knee = {1: 0.9, 4: 1.4, 5: 1.1}.get(mode, 0.9) * a
        hip = np.array([amp_hip * np.sin(p) for p in phs])
        knee = np.array([amp_knee * (0.5 - 0.5 * np.cos(p)) for p in phs])
        ankle_h = np.array([0.1 * (0.5 - 0.5 * np.cos(p)) for p in phs])
        com = 0.0 + (0.04 if mode == 4 else -0.04 if mode == 5 else 0.0) * (t % self.SEG)
        if self.noise_std:
            hip = hip + self._rng.normal(0, self.noise_std, 2)
            knee = knee + self._rng.normal(0, self.noise_std, 2)
            ankle_h = ankle_h + self._rng.normal(0, self.noise_std, 2)
            com += float(self._rng.normal(0, self.noise_std))
        return Kinematics(t=t, hip=hip, knee=knee, ankle_height=ankle_h,
                          torso_pitch=0.0, com_height=com, mode_gt=mode)


class WebcamPoseSource:
    """Live camera -> MediaPipe Tasks PoseLandmarker (VIDEO mode) -> Kinematics.

    Optional deps (cv2, mediapipe) imported lazily so the package still works
    headless with the synthetic source. Keeps `last_bgr` (raw frame) and
    `last_px` (33x2 pixel landmark coords) so the run loop can draw an overlay.
    Uses the Tasks API because mediapipe>=0.10.18 dropped the legacy
    `mp.solutions.pose`; needs the pose_landmarker .task model on disk."""
    def __init__(self, cam_index=0, fps=30, model_path=None,
                 smooth=True, mincutoff=0.5, beta=0.5):
        import cv2, mediapipe as mp           # guarded: only needed for live demo
        from mediapipe.tasks.python import vision, BaseOptions
        self.cv2, self.mp = cv2, mp
        self.smoother = OneEuroFilter(mincutoff, beta) if smooth else None
        model_path = os.path.abspath(model_path or _DEFAULT_POSE_MODEL)
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"pose model {model_path} missing -- download pose_landmarker_lite.task")
        self.cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"webcam {cam_index} did not open")
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO)
        self.lm = vision.PoseLandmarker.create_from_options(opts)
        self.t0 = time.perf_counter()
        self.last_bgr = None
        self.last_px = None                    # (33,2) pixel coords for overlay
        self.last_conf = None

    def read(self) -> Kinematics | None:
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.last_bgr = frame
        h, w = frame.shape[:2]
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        mpimg = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.perf_counter() - self.t0) * 1000)   # must be monotonic
        res = self.lm.detect_for_video(mpimg, ts_ms)
        if not res.pose_landmarks:
            self.last_px = None
            return None
        lms = res.pose_landmarks[0]
        arr = np.array([[p.x, p.y, p.z] for p in lms], np.float32)
        conf = np.array([p.visibility for p in lms], np.float32)
        if self.smoother is not None:                         # de-jitter landmarks
            t = time.perf_counter() - self.t0
            arr = self.smoother(arr.reshape(-1), t).reshape(33, 3)
        self.last_px = np.column_stack([arr[:, 0] * w, arr[:, 1] * h]).astype(int)
        self.last_conf = conf
        return pose_to_kinematics(PoseFrame(t=time.perf_counter() - self.t0,
                                            landmarks=arr, conf=conf))

    def close(self):
        self.cap.release(); self.lm.close()
