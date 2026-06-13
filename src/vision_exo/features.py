"""Kinematics -> feature vector for the vision-native predictor.

8 signed sagittal-plane scalars per frame; windows of these feed the SpikingGRU.
Kept small and vision-recoverable (monocular sagittal) so the same features come
out of SyntheticGaitSource and a real WebcamPoseSource.
"""
from __future__ import annotations
import numpy as np
from .bus import Kinematics

FEATURE_NAMES = ["hip_R", "hip_L", "knee_R", "knee_L",
                 "ankle_R", "ankle_L", "torso_pitch", "com_h"]
N_FEATURES = len(FEATURE_NAMES)


def kin_to_features(kin: Kinematics) -> np.ndarray:
    return np.array([kin.hip[0], kin.hip[1], kin.knee[0], kin.knee[1],
                     kin.ankle_height[0], kin.ankle_height[1],
                     kin.torso_pitch, kin.com_height], np.float32)
