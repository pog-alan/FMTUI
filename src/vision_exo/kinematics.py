"""PoseFrame -> Kinematics. Sagittal-plane joint angles from BlazePose landmarks.

MediaPipe Pose landmark indices used:
  11/12 shoulder, 23/24 hip, 25/26 knee, 27/28 ankle  (R uses even-ish; we map
  explicitly below). We work in the image (x,y) sagittal plane; y is flipped so
  up is positive. Depth (z) is noisy on a monocular cam, so we stay 2D.
"""
from __future__ import annotations
import numpy as np
from .bus import PoseFrame, Kinematics

# (shoulder, hip, knee, ankle) per leg, MediaPipe indices
R = (12, 24, 26, 28)
L = (11, 23, 25, 27)


def _angle(a, b, c):
    """Interior angle at b for points a-b-c, in radians (2D)."""
    ba, bc = a - b, c - b
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.arccos(np.clip(cosang, -1, 1)))


def pose_to_kinematics(pf: PoseFrame) -> Kinematics:
    lm = pf.landmarks.copy()
    lm[:, 1] = -lm[:, 1]                         # flip y so up is +
    p = lm[:, :2]                                # sagittal x,y
    hip_a, knee_a, ah = [], [], []
    for (sh, hp, kn, an) in (R, L):
        # hip flexion: thigh vs torso line; knee flexion: pi - interior angle
        hip_a.append(np.pi - _angle(p[sh], p[hp], p[kn]))
        knee_a.append(np.pi - _angle(p[hp], p[kn], p[an]))
        ah.append(p[an][1])
    torso = p[R[0]] - p[R[1]]                     # shoulder - hip
    torso_pitch = float(np.arctan2(torso[0], torso[1]))
    com_h = float((p[R[1]][1] + p[L[1]][1]) / 2)  # hip-midpoint height proxy
    return Kinematics(t=pf.t, hip=np.array(hip_a), knee=np.array(knee_a),
                      ankle_height=np.array(ah), torso_pitch=torso_pitch,
                      com_height=com_h)
