"""Kinematics -> SensorFrame: synthesise sensor-shaped signals.

Pseudo-IMU is physically well-defined (differentiate segment kinematics).
EMG cannot be synthesised faithfully from kinematics (it is muscle activation and
*leads* motion), so it is a clearly-labelled placeholder behind the EMGSource
interface; swap in real EMG (OYMotion / ADS1299) later without touching the loop.

The 30 pseudo-IMU channels mirror the ENABL3S IMU layout
(R/L shank+thigh, waist; 6-axis each), filled from the kinematics we can recover
from monocular vision. Honest limitation: 30 Hz vision is low-bandwidth vs a real
1 kHz IMU, and only the sagittal DOFs are observable -- good for control/demo, not
a substitute for a real IMU.
"""
from __future__ import annotations
import numpy as np
from .bus import Kinematics, SensorFrame


class EMGSource:
    """Interface for the EMG channel. Real hardware implements read(t)->(14,)."""
    def read(self, t: float) -> np.ndarray:
        return np.zeros(14, np.float32)


class ZeroEMG(EMGSource):
    """Honest placeholder: no EMG -> the predictor loses the anticipatory cue."""
    pass


class KinematicEMGProxy(EMGSource):
    """Crude activation proxy ~ rectified joint velocity in the action direction.
    Synthetic ONLY: keeps the data-pipeline shape valid for demos; it carries no
    real pre-motion (anticipatory) information."""
    def __init__(self):
        self._last = None; self._lt = None

    def from_kin(self, kin: Kinematics) -> np.ndarray:
        if self._last is None:
            self._last = (kin.hip.copy(), kin.knee.copy()); self._lt = kin.t
            return np.zeros(14, np.float32)
        dt = max(kin.t - self._lt, 1e-3)
        dhip = (kin.hip - self._last[0]) / dt
        dknee = (kin.knee - self._last[1]) / dt
        self._last = (kin.hip.copy(), kin.knee.copy()); self._lt = kin.t
        e = np.zeros(14, np.float32)              # map onto the 14 EMG slots
        e[[1, 8]] = np.abs(np.minimum(dknee, 0))  # MG-ish: knee flexion
        e[[5, 12]] = np.abs(np.maximum(dknee, 0))  # VL-ish: knee extension
        e[[0, 7]] = np.abs(dhip)                   # TA-ish
        return e


class SignalSynth:
    """Maintains short kinematics history to numerically differentiate into
    pseudo-IMU (angular velocity + linear acceleration proxies)."""
    def __init__(self, emg_source: EMGSource | None = None):
        self.emg_source = emg_source or ZeroEMG()
        self._hist: list[Kinematics] = []

    def update(self, kin: Kinematics) -> SensorFrame:
        self._hist.append(kin)
        if len(self._hist) > 3:
            self._hist.pop(0)
        imu = np.zeros(30, np.float32)
        if len(self._hist) >= 2:
            a, b = self._hist[-2], self._hist[-1]
            dt = max(b.t - a.t, 1e-3)
            # shank/thigh angular velocity from joint-angle derivatives (sagittal Gy)
            dhip = (b.hip - a.hip) / dt
            dknee = (b.knee - a.knee) / dt
            # layout per ENABL3S: [R_shank(6), R_thigh(6), L_shank(6), L_thigh(6), waist(6)]
            imu[3] = dhip[0] - dknee[0]   # R_shank Gy (abs shank ang vel)
            imu[9] = dhip[0]              # R_thigh Gy
            imu[15] = dhip[1] - dknee[1]  # L_shank Gy
            imu[21] = dhip[1]             # L_thigh Gy
            if len(self._hist) >= 3:
                c = self._hist[-3]
                ddcom = (self._hist[-1].com_height - 2 * b.com_height + c.com_height) / dt ** 2
                imu[26] = ddcom            # waist Az proxy (vertical accel)
        emg = (self.emg_source.from_kin(kin)
               if isinstance(self.emg_source, KinematicEMGProxy)
               else self.emg_source.read(kin.t))
        return SensorFrame(t=kin.t, emg=emg, imu=imu,
                           source_tag=type(self.emg_source).__name__)
