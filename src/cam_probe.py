"""Headless probe: open the local webcam and run MediaPipe Tasks PoseLandmarker
(VIDEO mode). Reports end-to-end fps + detection rate. No window."""
import time, numpy as np, cv2, mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

MODEL = r"D:\cyberbone\data\pose_landmarker_lite.task"


def probe(cam=0, n=60):
    cap = cv2.VideoCapture(cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"cam {cam}: NOT opened"); return
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH); h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL),
        running_mode=vision.RunningMode.VIDEO)
    lm = vision.PoseLandmarker.create_from_options(opts)
    for _ in range(5):
        cap.read()
    det = 0; t0 = time.perf_counter(); cap_t = pose_t = 0.0
    for i in range(n):
        a = time.perf_counter(); ok, frame = cap.read(); cap_t += time.perf_counter() - a
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        b = time.perf_counter()
        res = lm.detect_for_video(mpimg, int((time.perf_counter() - t0) * 1000))
        pose_t += time.perf_counter() - b
        det += int(bool(res.pose_landmarks))
    dt = time.perf_counter() - t0
    print(f"cam{cam}: {w:.0f}x{h:.0f}  {n/dt:.1f} fps end-to-end  "
          f"(cap {1000*cap_t/n:.1f}ms, pose {1000*pose_t/n:.1f}ms)  detect={det}/{n}")
    cap.release(); lm.close()


if __name__ == "__main__":
    for c in (0, 1):
        probe(cam=c, n=60)
