"""Web dashboard for the vision-driven exoskeleton closed loop.

  backend : a single Engine thread runs source -> pose -> features -> predictor
            -> assist controller -> MuJoCo, and publishes the annotated camera
            frame (MJPEG), the MuJoCo render (MJPEG) and a telemetry dict.
  control : live switch of inference device (CPU/GPU/NPU/torch), predictor,
            source (webcam/synthetic) and the phase gate; one-click clip record.
  stats   : firing rate + energy-vs-GRU are always computed from a torch SNN
            forward (cheap), so the SNN selling point stays live on every device;
            latency reflects the *selected* backend.

Run (from D:\\cyberbone):
  $env:PYTHONPATH="D:\\cyberbone\\src"
  .venv\\Scripts\\python -m vision_exo.webui            # then open http://127.0.0.1:8010
"""
from __future__ import annotations
import os, sys, time, threading, argparse
from collections import deque
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # src/
import torch, cv2
import openvino as ov
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse, HTMLResponse
import uvicorn

from snn_models import SpikingGRU, synops_and_rate, gru_macs
from vision_exo.sources import SyntheticGaitSource, WebcamPoseSource
from vision_exo.synth import SignalSynth, ZeroEMG, KinematicEMGProxy
from vision_exo.predictor import PhaseEstimator, LW
from vision_exo.bus import Intent, Kinematics, AssistCommand
from vision_exo.controller import AssistController

# canonical sagittal gait profile per mode (same shape SyntheticGaitSource uses):
# hip = A_hip*sin(2pi*phase), knee = A_knee*(0.5-0.5cos(2pi*phase))
_AMP_HIP = {1: 0.5, 4: 0.8, 5: 0.6, 6: 0.0}
_AMP_KNEE = {1: 0.9, 4: 1.4, 5: 1.1, 6: 0.0}
_ZERO_CMD = AssistCommand(t=0.0, joint_torque=np.zeros(4), active_mode=LW)


def future_kinematics(mode, phase01, period_frames, horizon_s, fps, com_h=0.0):
    """Forecast leg angles `horizon_s` ahead: advance each leg's gait phase by the
    horizon (using the estimated period) and evaluate the predicted mode's profile.
    A kinematic forward projection of the recognised intent -- the anticipation."""
    hip, knee, ank = np.zeros(2), np.zeros(2), np.zeros(2)
    ah, ak = _AMP_HIP.get(mode, 0.5), _AMP_KNEE.get(mode, 0.9)
    for leg in range(2):
        per_s = max(period_frames[leg] / fps, 1e-3)
        fp = (phase01[leg] + horizon_s / per_s) % 1.0
        p = 2 * np.pi * fp
        hip[leg] = ah * np.sin(p)
        knee[leg] = ak * (0.5 - 0.5 * np.cos(p))
        ank[leg] = 0.1 * (0.5 - 0.5 * np.cos(p))
    return Kinematics(t=0.0, hip=hip, knee=knee, ankle_height=ank,
                      torso_pitch=0.0, com_height=com_h, mode_gt=-1)
from vision_exo.exosim import MujocoExoSim
from vision_exo.features import kin_to_features, N_FEATURES
from vision_exo.display import draw_overlay, MODE_NAMES
from vision_exo.forecaster import OnlineForecaster

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, os.pardir, "data")
E_MAC, E_AC = 4.6, 0.9          # pJ, 45nm estimate (MAC/AC ratio ~5.1x)


class Engine:
    def __init__(self, weights, ir_path=None, fps=30):
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        self.win, self.n_cls, self.hidden = ck["win"], ck["n_cls"], ck["hidden"]
        self.mu = np.asarray(ck["mu"], np.float32); self.sd = np.asarray(ck["sd"], np.float32)
        self.model = SpikingGRU(N_FEATURES, self.n_cls, hidden=self.hidden)
        self.model.load_state_dict(ck["state"]); self.model.eval()
        self.fps = fps
        self.ir_path = ir_path or os.path.join(DATA, "vision_snn_npu.xml")
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": os.path.join(DATA, "ov_cache")})
        self._ov = {}                                  # device -> infer_request
        self.cfg = {"source": "synthetic", "predictor": "snn", "device": "torch",
                    "gate": True, "emg": "zero", "horizon_ms": 400, "train": False}
        self.lock = threading.Lock()
        self.cam_jpeg = None; self.pred_jpeg = None; self.exo_ok = True
        self.tel = {"mode": "-", "assist": "-", "conf": 0.0, "phase": [0, 0],
                    "fps": 0.0, "latency_ms": 0.0, "firing": 0.0, "energy_x": 0.0,
                    "device": "torch", "predictor": "snn", "source": "synthetic",
                    "gate": True, "recording": False, "rec_n": 0, "detect": True,
                    "horizon_ms": 400, "train": False, "learned": False,
                    "train_steps": 0, "forecast_loss": None}
        self.buf = deque(maxlen=self.win)
        self.phase = PhaseEstimator(fps=fps)
        self.controller = AssistController(gate=True)
        self.exo_pred = MujocoExoSim(fps=fps)     # second plant: shows the FORECAST legs
        self.forecaster = OnlineForecaster(n_feat=N_FEATURES, win=16, hidden=32,
                                           horizon_frames=round(0.4 * fps))
        self._fc_lock = threading.Lock()
        self.fc_path = os.path.join(DATA, "forecaster.pt")
        self._learned_active = False              # latched on once train mode used
        self._fc_loss = None
        if os.path.exists(self.fc_path):          # resume a previously saved learner
            try:
                self.forecaster.load(self.fc_path); self._learned_active = True
                print(f"loaded saved forecaster ({self.forecaster.steps} steps)", flush=True)
            except Exception as e:
                print("could not load saved forecaster:", e)
        self._rec = None                               # list of (feat, label) when recording
        self._rec_label = LW
        self._stop = False
        self._cur_source = None; self._src = None
        self.thread = threading.Thread(target=self.loop, daemon=True); self.thread.start()

    # ---- inference backends ----
    def _ov_request(self, device):
        if device not in self._ov:
            compiled = self.core.compile_model(self.core.read_model(self.ir_path), device)
            self._ov[device] = compiled.create_infer_request()
        return self._ov[device]

    def _build_source(self, name):
        if self._src is not None and hasattr(self._src, "close"):
            try: self._src.close()
            except Exception: pass
        self._src = (WebcamPoseSource(fps=self.fps) if name == "webcam"
                     else SyntheticGaitSource(fps=self.fps, realtime=True,
                                              amp_jitter=0.12, noise_std=0.01))
        self._cur_source = name

    # ---- main loop ----
    def loop(self):
        synth = SignalSynth(ZeroEMG())
        t_prev = time.perf_counter(); fps_ema = float(self.fps); lat_ema = 0.0
        while not self._stop:
            cfg = dict(self.cfg)
            self.controller.gate = cfg["gate"]
            if cfg["source"] != self._cur_source:
                try:
                    self._build_source(cfg["source"])
                except Exception as e:
                    self.cfg["source"] = "synthetic"; self._build_source("synthetic")
                    print("source switch failed:", e)
            kin = self._src.read()
            detect = kin is not None
            if not detect:
                self._publish_cam(getattr(self._src, "last_bgr", None), None, None, None, None,
                                  fps_ema, cfg, lat_ema, detect=False)
                time.sleep(0.005); continue
            feat = kin_to_features(kin)
            self.buf.append(feat)
            intent_mode, conf, firing, energy_x, lat = LW, 0.3, 0.0, 0.0, 0.0
            if len(self.buf) == self.win:
                win = ((np.stack(self.buf) - self.mu) / self.sd).astype(np.float32)
                x_np = win[None]
                with torch.no_grad():                  # torch forward = stats (always) + maybe pred
                    t0 = time.perf_counter()
                    logits_t, stats, mean_rate = self.model(torch.from_numpy(x_np))
                    t_torch = time.perf_counter() - t0
                firing = float(mean_rate)
                syn, _ = synops_and_rate(stats, N_FEATURES, self.hidden, self.n_cls)
                macs = gru_macs(N_FEATURES, self.hidden, self.n_cls, self.win)
                energy_x = (macs * E_MAC) / (syn * E_AC + 1e-9)
                if cfg["device"] == "torch":
                    logits = logits_t.numpy()[0]; lat = t_torch * 1e3
                else:
                    t0 = time.perf_counter()
                    req = self._ov_request(cfg["device"])
                    logits = list(req.infer({0: x_np}).values())[0][0]
                    lat = (time.perf_counter() - t0) * 1e3
                e = np.exp(logits - logits.max()); p = e / e.sum()
                intent_mode = int(p.argmax()); conf = float(p[intent_mode])
                lat_ema = 0.85 * lat_ema + 0.15 * lat if lat_ema else lat
            ph = self.phase.update(kin.ankle_height)
            intent = Intent(t=kin.t, mode=intent_mode, conf=conf, phase=ph)
            cmd = self.controller.update(intent, kin)
            # --- forecast pane: online-learned model, or analytic phase extrapolation ---
            hz_ms = int(cfg.get("horizon_ms", 400)); hz = hz_ms / 1000.0
            train = bool(cfg.get("train", False))
            if train:
                self._learned_active = True           # latch: stay on learned forecaster
            self.forecaster.set_horizon(round(hz * self.fps))
            with self._fc_lock:
                pred_feat, floss = self.forecaster.step(feat, train=train)
            if self._learned_active and pred_feat is not None:
                fk = pred_feat
                fut = Kinematics(t=kin.t, hip=fk[0:2], knee=fk[2:4],
                                 ankle_height=fk[4:6], torso_pitch=float(fk[6]),
                                 com_height=float(fk[7]), mode_gt=-1)
                self._fc_loss = floss
            else:
                fut = future_kinematics(intent.mode, ph, self.phase._period, hz,
                                        self.fps, com_h=kin.com_height)
            self.exo_pred.step(fut, _ZERO_CMD)        # PD-track the forecast legs
            if self._rec is not None and len(self.buf) == self.win:
                self._rec.append((feat, self._rec_label))
            now = time.perf_counter()
            fps_ema = 0.9 * fps_ema + 0.1 / max(now - t_prev, 1e-6); t_prev = now
            self._publish_cam(self._src.last_bgr if hasattr(self._src, "last_bgr") else None,
                              getattr(self._src, "last_px", None),
                              getattr(self._src, "last_conf", None),
                              intent, cmd, fps_ema, cfg, lat_ema,
                              firing=firing, energy_x=energy_x, detect=True, kin=kin)
            self._publish_pred(intent.mode, hz_ms, train)
            # both sources self-pace (synthetic realtime=True waits; webcam capture blocks)

    def _synth_frame(self):
        """Plain dark panel for the synthetic source (stick figure drawn on top)."""
        img = np.full((420, 560, 3), 26, np.uint8)
        cv2.putText(img, "synthetic gait (no camera)", (12, 408),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (110, 160, 110), 1)
        return img

    def _publish_cam(self, bgr, px, conf, intent, cmd, fps, cfg, lat, *,
                     firing=0.0, energy_x=0.0, detect=True, kin=None):
        from vision_exo.display import draw_stick_figure
        sourceless = bgr is None
        bgr = self._synth_frame() if sourceless else bgr.copy()
        if sourceless and kin is not None:
            bgr = draw_stick_figure(cv2, bgr, kin)       # stick skeleton from kinematics
        if intent is not None:
            bgr = draw_overlay(cv2, bgr, px, conf, intent, cmd, fps,
                               f"{cfg['predictor']}/{cfg['device']}", cfg["gate"],
                               skeleton=not sourceless)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            if ok: self.cam_jpeg = jpg.tobytes()
            if intent is not None:
                self.tel.update({
                    "mode": MODE_NAMES.get(intent.mode, "?"),
                    "assist": MODE_NAMES.get(cmd.active_mode, "?"),
                    "conf": round(intent.conf, 2), "phase": [round(float(intent.phase[0]), 2),
                    round(float(intent.phase[1]), 2)], "firing": round(firing * 100, 1),
                    "energy_x": round(energy_x, 0), "latency_ms": round(lat, 2)})
            self.tel.update({"fps": round(fps, 1), "device": cfg["device"],
                             "predictor": cfg["predictor"], "source": cfg["source"],
                             "gate": cfg["gate"], "recording": self._rec is not None,
                             "rec_n": len(self._rec) if self._rec is not None else 0,
                             "detect": detect})

    def _publish_pred(self, mode, horizon_ms, train):
        learned = self._learned_active
        loss = self._fc_loss
        with self.lock:                                # telemetry always updates
            self.tel.update({"horizon_ms": horizon_ms, "train": train,
                             "learned": learned, "train_steps": self.forecaster.steps,
                             "forecast_loss": (round(loss, 4) if loss is not None else None)})
        if not self.exo_ok:
            return
        try:
            rgb = self.exo_pred.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            f = cv2.FONT_HERSHEY_SIMPLEX
            tag = "LEARNED" if learned else "analytic"
            col = (60, 220, 120) if learned else (60, 200, 255)
            cv2.putText(bgr, f"+{horizon_ms} ms {tag}", (12, 26), f, 0.62, col, 2)
            if learned:
                ls = f"loss {loss:.4f}" if loss is not None else "loss --"
                rec = " * TRAINING" if train else " (frozen)"
                cv2.putText(bgr, ls + rec, (12, 50), f, 0.58,
                            (80, 255, 160) if train else (170, 170, 170), 2)
            else:
                cv2.putText(bgr, f"intent: {MODE_NAMES.get(mode, '?')}", (12, 50), f, 0.6,
                            (120, 255, 120), 2)
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with self.lock:
                if ok: self.pred_jpeg = jpg.tobytes()
        except Exception as e:
            self.exo_ok = False
            print("MuJoCo offscreen render unavailable (no GL context?):", e)

    # ---- control ----
    def set_cfg(self, **kw):
        for k, v in kw.items():
            if k in self.cfg:
                self.cfg[k] = v

    def forecaster_io(self, action):
        if action == "save":
            with self._fc_lock:
                self.forecaster.save(self.fc_path)
            return {"saved": os.path.basename(self.fc_path), "steps": self.forecaster.steps}
        if action == "load":
            if not os.path.exists(self.fc_path):
                return {"loaded": None, "error": "no saved forecaster on disk"}
            try:
                with self._fc_lock:
                    self.forecaster.load(self.fc_path)
                self._learned_active = True
                return {"loaded": os.path.basename(self.fc_path), "steps": self.forecaster.steps}
            except Exception as e:
                return {"loaded": None, "error": str(e)}
        return {"error": f"unknown action {action}"}

    def record(self, action, label=None):
        if action == "start":
            self._rec = []; self._rec_label = int(label) if label is not None else LW
            return {"recording": True}
        elif action == "set_label" and label is not None:
            self._rec_label = int(label); return {"label": self._rec_label}
        else:  # stop -> save
            if not self._rec:
                self._rec = None; return {"saved": None, "n": 0}
            X = np.stack([f for f, _ in self._rec]).astype(np.float32)
            y = np.array([l for _, l in self._rec], np.int64)
            os.makedirs(os.path.join(DATA, "recordings"), exist_ok=True)
            path = os.path.join(DATA, "recordings", f"rec_{int(time.time())}.npz")
            np.savez(path, X=X, y=y, win=self.win)
            n = len(self._rec); self._rec = None
            return {"saved": os.path.basename(path), "n": n}


def make_app(engine: Engine):
    app = FastAPI()

    def mjpeg(get):
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            with engine.lock:
                j = get()
            if j is None:
                time.sleep(0.03); continue
            yield boundary + j + b"\r\n"
            time.sleep(1.0 / 30)

    @app.get("/")
    def index():
        return HTMLResponse(open(os.path.join(HERE, "static", "index.html"), encoding="utf-8").read())

    @app.get("/stream/cam")
    def stream_cam():
        return StreamingResponse(mjpeg(lambda: engine.cam_jpeg),
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/stream/pred")
    def stream_pred():
        return StreamingResponse(mjpeg(lambda: engine.pred_jpeg),
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/telemetry")
    def telemetry():
        with engine.lock:
            return JSONResponse(dict(engine.tel, exo_ok=engine.exo_ok))

    @app.post("/control")
    async def control(req: Request):
        engine.set_cfg(**(await req.json()))
        return JSONResponse({"ok": True, "cfg": engine.cfg})

    @app.post("/record")
    async def record(req: Request):
        b = await req.json()
        return JSONResponse(engine.record(b.get("action"), b.get("label")))

    @app.post("/forecaster")
    async def forecaster(req: Request):
        b = await req.json()
        return JSONResponse(engine.forecaster_io(b.get("action")))

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(DATA, "vision_snn.pt"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    engine = Engine(args.weights, fps=args.fps)
    print(f"vision-exo UI -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(make_app(engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
