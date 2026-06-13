"""Simulated exoskeleton (physics backend). Default: MuJoCo (free, CPU, has
Python 3.12 Windows wheels and a built-in viewer). The backend is behind the
ExoSim interface so a PyBullet backend can replace it later (PyBullet has no
cp312 Windows wheel without MSVC build tools, hence MuJoCo as the default).

The plant is a fixed-torso bilateral sagittal leg model (hip+knee per leg). Each
joint is torque-controlled: a PD term tracks the human's joint angle (the exo
"follows" the wearer) plus the controller's assist torque on top.
"""
from __future__ import annotations
import numpy as np
from .bus import Kinematics, AssistCommand, ExoState

MJCF = """
<mujoco model="exo_legs">
  <option gravity="0 0 -9.81" timestep="0.005"/>
  <default>
    <joint type="hinge" axis="0 1 0" damping="0.6"/>
    <geom type="capsule" size="0.04" rgba="0.55 0.65 0.85 1"/>
    <motor ctrlrange="-60 60" gear="1"/>
  </default>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom type="plane" size="3 3 0.1" pos="0 0 -1.25" rgba="0.85 0.85 0.85 1"/>
    <body name="torso" pos="0 0 0.45">
      <geom type="box" size="0.10 0.12 0.14" rgba="0.30 0.30 0.35 1"/>
      <body name="R_thigh" pos="0 -0.11 -0.1">
        <joint name="R_hip" range="-1.4 1.4"/>
        <geom fromto="0 0 0 0 0 -0.40"/>
        <body name="R_shank" pos="0 0 -0.40">
          <joint name="R_knee" range="-2.4 0.1"/>
          <geom fromto="0 0 0 0 0 -0.40"/>
          <geom name="R_foot" type="capsule" fromto="0 0 -0.40 0.13 0 -0.40" size="0.03"/>
        </body>
      </body>
      <body name="L_thigh" pos="0 0.11 -0.1">
        <joint name="L_hip" range="-1.4 1.4"/>
        <geom fromto="0 0 0 0 0 -0.40"/>
        <body name="L_shank" pos="0 0 -0.40">
          <joint name="L_knee" range="-2.4 0.1"/>
          <geom fromto="0 0 0 0 0 -0.40"/>
          <geom name="L_foot" type="capsule" fromto="0 0 -0.40 0.13 0 -0.40" size="0.03"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="R_hip"  joint="R_hip"/>
    <motor name="R_knee" joint="R_knee"/>
    <motor name="L_hip"  joint="L_hip"/>
    <motor name="L_knee" joint="L_knee"/>
  </actuator>
</mujoco>
"""


class MujocoExoSim:
    """fps: kinematics rate; physics substeps to keep the sim stable per frame."""
    def __init__(self, fps=30, kp=30.0, kd=2.0):
        import mujoco
        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data = mujoco.MjData(self.model)
        self.kp, self.kd = kp, kd
        self.substeps = max(1, int((1.0 / fps) / self.model.opt.timestep))
        self._viewer = None
        self._renderer = None
        self._cam = None

    @staticmethod
    def _targets(kin: Kinematics):
        # [R_hip, R_knee, L_hip, L_knee]; knee flexion is negative in this model
        return np.array([kin.hip[0], -kin.knee[0], kin.hip[1], -kin.knee[1]])

    def step(self, kin: Kinematics, cmd: AssistCommand) -> ExoState:
        tgt = self._targets(kin)
        q, qd = self.data.qpos[:4], self.data.qvel[:4]
        tau = self.kp * (tgt - q) - self.kd * qd + cmd.joint_torque  # track + assist
        tau = np.clip(tau, -60, 60)
        self.data.ctrl[:] = tau
        for _ in range(self.substeps):
            self.mj.mj_step(self.model, self.data)
        return ExoState(t=kin.t, q=self.data.qpos[:4].copy(),
                        qd=self.data.qvel[:4].copy(), applied_torque=tau.copy())

    def open_viewer(self):
        import mujoco.viewer
        self._viewer = self.mj.viewer.launch_passive(self.model, self.data)
        return self._viewer

    def sync(self):
        if self._viewer is not None:
            self._viewer.sync()

    def render(self, width=420, height=420):
        """Offscreen RGB render (H,W,3 uint8) for web streaming. Needs a GL
        context; raises on headless boxes without one (caller degrades)."""
        if self._renderer is None:
            self._renderer = self.mj.Renderer(self.model, height, width)
            cam = self.mj.MjvCamera()
            cam.azimuth, cam.elevation, cam.distance = 110, -12, 2.3
            cam.lookat[:] = [0.12, 0.0, -0.35]
            self._cam = cam
        self._renderer.update_scene(self.data, self._cam)
        return self._renderer.render()
