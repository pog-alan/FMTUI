# FMTUI — Spiking Networks for Exoskeleton Locomotion-Intent Recognition

A CPU-only research + demo project on **spiking neural networks (SNN)** for
lower-limb exoskeleton **locomotion-intent recognition**, plus a **vision-driven
real-time closed-loop demo** (webcam → pose → intent → simulated exoskeleton).

Two complementary tracks:

1. **Research (EMG+IMU, ENABL3S dataset).** A "Spiking GRU" (recurrent LIF +
   surrogate-gradient BPTT) for walk / stair / ramp / stand recognition, with a
   firing-rate penalty for energy efficiency. Rigorous subject-independent eval.
2. **Demo (vision).** The same SNN architecture, retrained on monocular gait
   features, drives a MuJoCo exoskeleton in a real-time browser dashboard — with
   live device switching (Intel CPU / iGPU / NPU via OpenVINO) and an online
   self-supervised forecaster you can train live.

> CPU-only by design (no NVIDIA GPU). Inference also runs on an Intel Core Ultra
> **AI Boost NPU** and Arc iGPU through OpenVINO.

![vision-exo demo](docs/demo.png)

*Left: live skeleton + intent HUD. Right: the legs forecast +400 ms ahead by an
online self-supervised model trained live on its own prediction error.*

## Key results (ENABL3S, subject-independent, Task A)

| | macro-F1 | firing rate | energy vs GRU* |
|---|---|---|---|
| GRU baseline | 0.811 | — | 1× |
| Spiking GRU (rate enc.) | 0.818 | 34% | 35× ↓ |
| **+ firing-rate penalty (λ=8)** | **0.828** | **9.8%** | **~119× ↓** |

- **Time-step ablation:** T can be cut 250→32 (8×) with accuracy held; energy
  drops a further ~8×. Below T=16 the SNN (not the task) breaks.
- **H2 anticipation + gait-phase gating:** tightening the gate cuts false
  switches ~38%; the lead-time ↔ false-trigger trade-off is mitigated, not
  eliminated (honest negative result).

\* *Energy is a 45 nm analytical estimate (SynOps × op-type), not silicon-measured.*
See the `M*_report.md` / `H2_*_report.md` files and `results_taskA_*.json`.

## The vision demo

```bash
# from the repo root, with src on PYTHONPATH
python -m vision_exo.webui          # open http://127.0.0.1:8010
```
Two panes — **left:** live skeleton & motion; **right:** forecast of the legs
+H ms ahead. Controls: device (CPU/GPU/NPU), source (synthetic/webcam), phase
gate, forecast horizon, **online self-supervised training** (+ save/load), and
clip recording for retraining. Full guide: **[`src/vision_exo/README.md`](src/vision_exo/README.md)**.

## Setup

```bash
python -m venv .venv && .venv/Scripts/activate          # Python 3.12
pip install torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
See **[`data/README.md`](data/README.md)** for the pose model + ENABL3S dataset
(neither is redistributed here).

## Layout
```
src/                 research code (data/models/train/report, encoding, snn_models, …)
src/vision_exo/      vision-driven closed-loop demo (web UI, predictor, forecaster, sim)
figures/             paper-grade figures
*_report.md          per-milestone results write-ups
results_taskA_*.json raw numbers behind the figures/tables
```

## Honest scope
The vision predictor ships as a **synthetic-gait placeholder**; record real
clips and retrain (`train_vision_snn.py --recordings`) for real-world accuracy.
Energy numbers are estimates; pure vision has no EMG lead-time (the right-pane
forecast is a phase extrapolation, not a learned anticipation).

## License
MIT — see [LICENSE](LICENSE).
