# data/

Large datasets and per-machine caches are **not** tracked in git. This folder
ships only the small trained vision model so the demo runs out-of-box.

## Tracked (committed)
- `vision_snn.pt` — trained vision SpikingGRU predictor (synthetic-gait placeholder)
- `vision_snn.onnx`, `vision_snn_npu.xml` / `.bin` — OpenVINO export for CPU/GPU/NPU

## You need to fetch these yourself

### MediaPipe pose model (for the webcam demo)
```bash
curl -L -o data/pose_landmarker_lite.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

### ENABL3S dataset (only for the SNN research / retraining the ENABL3S models)
Not redistributed here (it has its own license). Download from figshare
(Hu et al., "A novel dataset of lower-limb locomotion modes"), extract under
`data/enabl3s/`, then build the window cache with the data pipeline in `src/`.
The vision demo does **not** need ENABL3S.

## Generated at runtime (ignored)
`windows_taskA*.npz` (window cache), `ov_cache/` (OpenVINO NPU compile cache),
`recordings/` (your recorded clips), `forecaster.pt` (your online-trained model).
