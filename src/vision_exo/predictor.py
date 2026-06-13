"""Intent predictor. Modality-agnostic interface.

  HeuristicPredictor  : kinematics rule + phase; explicit PLACEHOLDER.
  SpikingGRUPredictor : the project SpikingGRU (snn_models.py) run on windows of
                        kinematic features -- the vision-native predictor.

Both share PhaseEstimator (the controller needs gait phase regardless of which
classifier picks the mode).
"""
from __future__ import annotations
import os, sys
import numpy as np
from collections import deque
from .bus import Kinematics, SensorFrame, Intent
from .features import kin_to_features, N_FEATURES

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/

# mode codes shared with ENABL3S: 1=LevelWalk 4=StairAsc 5=StairDesc 6=Stand
LW, SA, SD, STAND = 1, 4, 5, 6


class PhaseEstimator:
    """Per-leg gait phase in [0,1) from ankle-height heel-strike (local minimum)."""
    def __init__(self, fps=30, cadence_hz=0.9):
        self.fps = fps
        self._prev = None
        self._period = [fps / cadence_hz] * 2
        self._since = [0, 0]

    def update(self, ankle_height) -> np.ndarray:
        ah = np.asarray(ankle_height)
        prev = self._prev if self._prev is not None else ah
        ph = np.zeros(2)
        for i in range(2):
            self._since[i] += 1
            if ah[i] > prev[i] and self._since[i] > 0.5 * self._period[i]:
                self._period[i] = 0.6 * self._period[i] + 0.4 * self._since[i]
                self._since[i] = 0
            ph[i] = min(self._since[i] / max(self._period[i], 1), 1.0)
        self._prev = ah.copy()
        return ph


class Predictor:
    def predict(self, kin: Kinematics, sensor: SensorFrame) -> Intent: ...


class HeuristicPredictor(Predictor):
    def __init__(self, fps=30):
        self.phase = PhaseEstimator(fps=fps)
        self._knee_hist, self._com_hist, self.fps = [], [], fps

    def predict(self, kin: Kinematics, sensor: SensorFrame) -> Intent:
        ph = self.phase.update(kin.ankle_height)
        self._knee_hist.append(float(np.max(kin.knee)))
        self._com_hist.append(kin.com_height)
        if len(self._knee_hist) > self.fps:
            self._knee_hist.pop(0); self._com_hist.pop(0)
        knee_rom = float(np.ptp(self._knee_hist)) if len(self._knee_hist) > 3 else 0.0
        com_trend = (self._com_hist[-1] - self._com_hist[0]) if len(self._com_hist) > 3 else 0.0
        if knee_rom < 0.15:
            mode, conf = STAND, 0.6
        elif com_trend > 0.05 and float(np.max(kin.knee)) > 1.1:
            mode, conf = SA, 0.65
        elif com_trend < -0.05:
            mode, conf = SD, 0.6
        else:
            mode, conf = LW, 0.7
        return Intent(t=kin.t, mode=mode, conf=conf, phase=ph)


class SpikingGRUPredictor(Predictor):
    """Trained SpikingGRU over a sliding window of kinematic features.
    Loads a checkpoint saved by train_vision_snn.py. Until the window fills it
    falls back to a low-confidence LevelWalk so the loop still runs."""
    def __init__(self, weights_path: str, fps=30):
        import torch
        from snn_models import SpikingGRU
        self.torch = torch
        ck = torch.load(weights_path, map_location="cpu", weights_only=False)
        self.win = ck["win"]
        self.mu = torch.tensor(ck["mu"]); self.sd = torch.tensor(ck["sd"])
        self.model = SpikingGRU(N_FEATURES, ck["n_cls"], hidden=ck["hidden"])
        self.model.load_state_dict(ck["state"]); self.model.eval()
        self.buf = deque(maxlen=self.win)
        self.phase = PhaseEstimator(fps=fps)

    def predict(self, kin: Kinematics, sensor: SensorFrame) -> Intent:
        ph = self.phase.update(kin.ankle_height)
        self.buf.append(kin_to_features(kin))
        if len(self.buf) < self.win:
            return Intent(t=kin.t, mode=LW, conf=0.3, phase=ph)
        x = self.torch.tensor(np.stack(self.buf))[None]          # (1, win, 8)
        x = (x - self.mu) / self.sd                              # direct encoding
        with self.torch.no_grad():
            logits, _, _ = self.model(x)
            p = self.torch.softmax(logits, 1)[0]
            mode = int(p.argmax()); conf = float(p[mode])
        return Intent(t=kin.t, mode=mode, conf=conf, phase=ph)


class OVVisionPredictor(Predictor):
    """Same trained SpikingGRU, but run through OpenVINO on a chosen Intel device
    (CPU / GPU iGPU / NPU 'AI Boost'). The graph is the traced fixed-shape IR
    written by src/npu_vision.py; mu/sd/win come from the .pt checkpoint.

    NPU note: the first NPU compile of the 32-step unrolled recurrent graph is
    slow (~19 min), so model caching is enabled (CACHE_DIR) -- later loads are
    seconds. For this tiny model the CPU is ~12x faster than the NPU; NPU is
    only worth it to OFFLOAD inference off a CPU busy with physics + pose, and
    still leaves ~10x headroom over 30 fps."""
    def __init__(self, weights_path: str, device="NPU", ir_path=None,
                 cache_dir=None, fps=30):
        import torch, openvino as ov
        d = os.path.dirname(os.path.abspath(weights_path))
        ir_path = ir_path or os.path.join(d, "vision_snn_npu.xml")
        cache_dir = cache_dir or os.path.join(d, "ov_cache")
        if not os.path.exists(ir_path):
            raise FileNotFoundError(f"{ir_path} missing -- run: python src/npu_vision.py")
        ck = torch.load(weights_path, map_location="cpu", weights_only=False)
        self.win = ck["win"]
        self.mu = np.asarray(ck["mu"], np.float32); self.sd = np.asarray(ck["sd"], np.float32)
        core = ov.Core()
        os.makedirs(cache_dir, exist_ok=True)
        core.set_property({"CACHE_DIR": cache_dir})              # one-time NPU compile
        self.compiled = core.compile_model(core.read_model(ir_path), device)
        self.ireq = self.compiled.create_infer_request()
        self.device = device
        self.buf = deque(maxlen=self.win)
        self.phase = PhaseEstimator(fps=fps)

    def predict(self, kin: Kinematics, sensor: SensorFrame) -> Intent:
        ph = self.phase.update(kin.ankle_height)
        self.buf.append(kin_to_features(kin))
        if len(self.buf) < self.win:
            return Intent(t=kin.t, mode=LW, conf=0.3, phase=ph)
        x = ((np.stack(self.buf) - self.mu) / self.sd)[None].astype(np.float32)
        logits = list(self.ireq.infer({0: x}).values())[0][0]    # (n_cls,)
        e = np.exp(logits - logits.max()); p = e / e.sum()
        mode = int(p.argmax()); conf = float(p[mode])
        return Intent(t=kin.t, mode=mode, conf=conf, phase=ph)
