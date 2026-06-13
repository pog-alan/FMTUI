"""Assist controller: predicted mode + gait phase -> joint assist torques.

Gait-phase gating (the same idea as the H2 decision gate, gait.py): the ACTIVE
assist mode is only allowed to switch at a heel-strike, so a noisy mid-stride
prediction flip cannot make the assistance chatter. Per-mode torque profiles are
simple phase-shaped bumps -- a controllable placeholder for a tuned assist law.
"""
from __future__ import annotations
import numpy as np
from .bus import Intent, Kinematics, AssistCommand
from .predictor import LW, SA, SD, STAND


class AssistController:
    def __init__(self, gate=True, gain=12.0):
        self.gate = gate
        self.gain = gain
        self.active = LW
        self._cand = LW
        self._cand_run = 0

    def _maybe_switch(self, intent: Intent):
        # require a stable candidate, and (if gating) a heel-strike to commit
        if intent.mode == self._cand:
            self._cand_run += 1
        else:
            self._cand, self._cand_run = intent.mode, 1
        heel_strike = float(np.min(intent.phase)) < 0.08
        if self._cand_run >= 3 and (not self.gate or heel_strike):
            self.active = self._cand

    def update(self, intent: Intent, kin: Kinematics) -> AssistCommand:
        self._maybe_switch(intent)
        tau = np.zeros(4)                       # [R_hip, R_knee, L_hip, L_knee]
        for leg in (0, 1):
            ph = intent.phase[leg]
            stance = 0.5 - 0.5 * np.cos(2 * np.pi * ph)   # peaks mid-cycle
            hip_i, knee_i = leg * 2, leg * 2 + 1
            if self.active == SA:               # stair ascent: assist knee extension in stance
                tau[knee_i] = self.gain * stance
                tau[hip_i] = 0.5 * self.gain * stance
            elif self.active == SD:             # stair descent: eccentric knee support
                tau[knee_i] = -0.6 * self.gain * stance
            elif self.active == LW:             # level walking: light push-off
                tau[hip_i] = 0.4 * self.gain * (0.5 + 0.5 * np.sin(2 * np.pi * ph))
            # STAND -> no assist
        return AssistCommand(t=intent.t, joint_torque=tau, active_mode=self.active)
