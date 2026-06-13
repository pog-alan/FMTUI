"""Data contracts for the vision->exo closed loop.

Every stage exchanges one of these dataclasses, so the perception front-end
(vision / real EMG / real IMU / replay), predictor, controller and physics sim
are independently swappable. Angles in radians, time in seconds, torque in N*m.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class PoseFrame:
    """Raw pose-estimator output (e.g. MediaPipe BlazePose)."""
    t: float
    landmarks: np.ndarray            # (33, 3) normalised x,y,z
    conf: np.ndarray                 # (33,) visibility


@dataclass
class Kinematics:
    """Gait-relevant kinematics, the common currency for predictor + sim.
    Leg order: [Right, Left]."""
    t: float
    hip: np.ndarray                  # (2,) hip flexion angle
    knee: np.ndarray                 # (2,) knee flexion angle
    ankle_height: np.ndarray         # (2,) vertical ankle position (for gait phase)
    torso_pitch: float = 0.0
    com_height: float = 0.0
    mode_gt: int = -1                # optional ground-truth mode (synthetic source)


@dataclass
class SensorFrame:
    """Sensor-shaped signal matching the ENABL3S 44-channel layout, so the
    trained predictor can consume it. emg is a placeholder until real EMG."""
    t: float
    emg: np.ndarray                  # (14,) placeholder / proxy / real
    imu: np.ndarray                  # (30,) pseudo-IMU synthesised from kinematics
    source_tag: str = "vision"


@dataclass
class Intent:
    """Predictor output."""
    t: float
    mode: int
    conf: float
    phase: np.ndarray = field(default_factory=lambda: np.zeros(2))  # gait phase [0,1) per leg


@dataclass
class AssistCommand:
    t: float
    joint_torque: np.ndarray         # (4,) [R_hip, R_knee, L_hip, L_knee] assist
    active_mode: int


@dataclass
class ExoState:
    t: float
    q: np.ndarray                    # (4,) joint angles
    qd: np.ndarray                   # (4,) joint velocities
    applied_torque: np.ndarray       # (4,) total torque applied
