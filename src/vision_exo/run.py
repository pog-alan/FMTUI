"""Wire and run the closed loop.

Examples (from D:\\cyberbone):
  # headless verification with the synthetic walker (no camera needed)
  .venv\\Scripts\\python -m vision_exo.run --source synthetic --steps 300

  # live demo: webcam -> MediaPipe -> predictor -> MuJoCo viewer
  .venv\\Scripts\\python -m vision_exo.run --source webcam --view --realtime
"""
from __future__ import annotations
import argparse, sys, os, time
import numpy as np

# allow running as a script or as a module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vision_exo.sources import SyntheticGaitSource, WebcamPoseSource
from vision_exo.synth import SignalSynth, ZeroEMG, KinematicEMGProxy
from vision_exo.predictor import HeuristicPredictor, SpikingGRUPredictor, OVVisionPredictor
from vision_exo.controller import AssistController
from vision_exo.exosim import MujocoExoSim
from vision_exo.bus import Kinematics

MODE_NAMES = {1: "LevelWalk", 4: "StairAsc", 5: "StairDesc", 6: "Stand"}


def build_source(name, fps, realtime):
    if name == "synthetic":
        return SyntheticGaitSource(fps=fps, realtime=realtime)
    if name == "webcam":
        return WebcamPoseSource(fps=fps)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "webcam"], default="synthetic")
    ap.add_argument("--predictor", choices=["heuristic", "snn"], default="heuristic")
    ap.add_argument("--device", choices=["torch", "CPU", "GPU", "NPU"], default="torch",
                    help="snn backend: torch (default) or OpenVINO on Intel CPU/GPU/NPU")
    ap.add_argument("--weights", default=r"D:\cyberbone\data\vision_snn.pt")
    ap.add_argument("--steps", type=int, default=300, help="0 = run until source ends")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--emg", choices=["zero", "proxy"], default="zero")
    ap.add_argument("--gate", action="store_true", default=True)
    ap.add_argument("--no-gate", dest="gate", action="store_false")
    ap.add_argument("--view", action="store_true", help="MuJoCo passive viewer")
    ap.add_argument("--show", action="store_true", help="webcam window w/ pose+HUD overlay")
    ap.add_argument("--realtime", action="store_true")
    args = ap.parse_args()

    src = build_source(args.source, args.fps, args.realtime)
    synth = SignalSynth(KinematicEMGProxy() if args.emg == "proxy" else ZeroEMG())
    if args.predictor != "snn":
        predictor = HeuristicPredictor(fps=args.fps)
    elif args.device == "torch":
        predictor = SpikingGRUPredictor(args.weights, fps=args.fps)
    else:
        predictor = OVVisionPredictor(args.weights, device=args.device, fps=args.fps)
    controller = AssistController(gate=args.gate)
    exo = MujocoExoSim(fps=args.fps)
    viewer = exo.open_viewer() if args.view else None

    dev_label = (f"snn/{args.device}" if args.predictor == "snn" else "heuristic")
    show = args.show
    if show:
        import cv2
        from vision_exo.display import draw_overlay
        cv2.namedWindow("vision-exo", cv2.WINDOW_NORMAL)

    print(f"loop: source={args.source} fps={args.fps} emg={args.emg} "
          f"gate={args.gate} view={args.view} show={show} pred={dev_label}", flush=True)

    n = 0; switches = 0; last_active = None
    correct = 0; labelled = 0; track_err = []
    t_loop = time.perf_counter(); t_prev = t_loop; fps_ema = float(args.fps)
    while args.steps == 0 or n < args.steps:
        kin = src.read()
        if kin is None:
            if args.source == "webcam":
                if show and getattr(src, "last_bgr", None) is not None:
                    cv2.imshow("vision-exo", src.last_bgr)   # keep video live on missed pose
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        break
                continue
            break
        sensor = synth.update(kin)
        intent = predictor.predict(kin, sensor)
        cmd = controller.update(intent, kin)
        st = exo.step(kin, cmd)
        if viewer is not None:
            exo.sync()
            if not viewer.is_running():
                break

        now = time.perf_counter()
        fps_ema = 0.9 * fps_ema + 0.1 / max(now - t_prev, 1e-6); t_prev = now
        if show and getattr(src, "last_bgr", None) is not None:
            frame = draw_overlay(cv2, src.last_bgr.copy(), getattr(src, "last_px", None),
                                 getattr(src, "last_conf", None), intent, cmd,
                                 fps_ema, dev_label, args.gate)
            cv2.imshow("vision-exo", frame)
            if (cv2.waitKey(1) & 0xFF) == 27:        # ESC
                break

        if cmd.active_mode != last_active:
            switches += 1; last_active = cmd.active_mode
        if kin.mode_gt >= 0:
            labelled += 1; correct += int(intent.mode == kin.mode_gt)
        tgt = MujocoExoSim._targets(kin)
        track_err.append(float(np.mean(np.abs(tgt - st.q))))
        n += 1
        if n % max(1, args.fps) == 0:
            acc = f" predacc={correct/labelled:.2f}" if labelled else ""
            print(f"  t={kin.t:5.1f}s pred={MODE_NAMES.get(intent.mode,'?'):9s} "
                  f"active={MODE_NAMES.get(cmd.active_mode,'?'):9s} "
                  f"phase=[{intent.phase[0]:.2f},{intent.phase[1]:.2f}] "
                  f"track_err={np.mean(track_err[-args.fps:]):.3f}rad{acc}", flush=True)

    dt = time.perf_counter() - t_loop
    print(f"\nframes={n} wall={dt:.1f}s ({n/dt:.0f} fps) mode_switches={switches} "
          f"mean_track_err={np.mean(track_err):.3f}rad"
          + (f" pred_acc_vs_gt={correct/labelled:.2f}" if labelled else ""), flush=True)
    if args.source == "webcam":
        src.close()
    if show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
