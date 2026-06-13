"""Live demo overlay: draw the BlazePose skeleton + an intent/assist HUD onto the
webcam frame. Pure cv2 drawing so it has no effect on the closed loop itself."""
from __future__ import annotations
import numpy as np

# BlazePose (33-landmark) connections, lower-body emphasised for the exo demo
_TORSO = [(11, 12), (11, 23), (12, 24), (23, 24)]
_ARMS = [(11, 13), (13, 15), (12, 14), (14, 16)]
_LEGS = [(23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
         (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)]

MODE_NAMES = {1: "LevelWalk", 4: "StairAsc", 5: "StairDesc", 6: "Stand"}
_MODE_COLOR = {1: (80, 220, 80), 4: (60, 180, 255), 5: (255, 160, 60),
               6: (200, 200, 200)}     # BGR


def draw_stick_figure(cv2, img, kin):
    """Sagittal stick figure from hip/knee angles -- the 'skeleton' for sources
    without a camera image (synthetic). Side view, both legs from a shared hip."""
    import numpy as np
    h, w = img.shape[:2]
    hx, hy = w // 2, int(h * 0.42)
    L = int(h * 0.20)                                   # segment length px
    cv2.line(img, (hx, hy), (hx, hy - L), (190, 190, 190), 4)        # torso
    cv2.circle(img, (hx, hy - L - 14), 13, (190, 190, 190), 3)       # head
    for leg, col in ((0, (90, 170, 255)), (1, (0, 230, 255))):       # R, L
        hip, knee = float(kin.hip[leg]), float(kin.knee[leg])
        kx, ky = hx + int(L * np.sin(hip)), hy + int(L * np.cos(hip))
        sa = hip - knee                                  # shank bends back on flexion
        ax, ay = kx + int(L * np.sin(sa)), ky + int(L * np.cos(sa))
        fx = ax + int(0.4 * L * np.cos(sa))              # short foot forward
        fy = ay + int(0.4 * L * np.sin(sa))
        cv2.line(img, (hx, hy), (kx, ky), col, 5)        # thigh
        cv2.line(img, (kx, ky), (ax, ay), col, 5)        # shank
        cv2.line(img, (ax, ay), (fx, fy), col, 4)        # foot
        for px_, py_ in ((kx, ky), (ax, ay)):
            cv2.circle(img, (px_, py_), 5, (255, 255, 255), -1)
    cv2.circle(img, (hx, hy), 6, (255, 255, 255), -1)    # hip
    return img


def draw_overlay(cv2, bgr, px, conf, intent, cmd, fps, device, gated, skeleton=True):
    h, w = bgr.shape[:2]
    # ---- skeleton (real pose); skip entirely when caller draws its own ----
    if skeleton:
        if px is not None:
            for a, b in _TORSO + _ARMS:
                cv2.line(bgr, tuple(px[a]), tuple(px[b]), (180, 180, 180), 2)
            for a, b in _LEGS:
                cv2.line(bgr, tuple(px[a]), tuple(px[b]), (0, 230, 255), 3)
            for i in (23, 24, 25, 26, 27, 28):          # hips/knees/ankles
                c = (0, 0, 255) if conf is None or conf[i] < 0.5 else (0, 255, 0)
                cv2.circle(bgr, tuple(px[i]), 5, c, -1)
        else:
            cv2.putText(bgr, "no pose", (w // 2 - 60, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    # ---- HUD panel ----
    panel = bgr.copy()
    cv2.rectangle(panel, (0, 0), (300, 150), (30, 30, 30), -1)
    cv2.addWeighted(panel, 0.55, bgr, 0.45, 0, bgr)
    f = cv2.FONT_HERSHEY_SIMPLEX
    pcol = _MODE_COLOR.get(intent.mode, (255, 255, 255))
    acol = _MODE_COLOR.get(cmd.active_mode, (255, 255, 255))
    cv2.putText(bgr, f"pred  {MODE_NAMES.get(intent.mode,'?')} {intent.conf:.2f}",
                (10, 28), f, 0.6, pcol, 2)
    cv2.putText(bgr, f"assist {MODE_NAMES.get(cmd.active_mode,'?')}"
                f"{'  (gated)' if gated else ''}", (10, 54), f, 0.6, acol, 2)
    tau_pk = float(np.max(np.abs(cmd.joint_torque)))
    cv2.putText(bgr, f"phase L{intent.phase[1]:.2f} R{intent.phase[0]:.2f}",
                (10, 80), f, 0.55, (220, 220, 220), 1)
    cv2.putText(bgr, f"tau_pk {tau_pk:4.1f} Nm", (10, 104), f, 0.55, (220, 220, 220), 1)
    cv2.putText(bgr, f"{fps:4.1f} fps  | {device}", (10, 130), f, 0.55,
                (120, 255, 120), 2)
    # phase bars (R, L) top-right
    bx = w - 130
    for i, (lbl, ph) in enumerate([("R", intent.phase[0]), ("L", intent.phase[1])]):
        y = 24 + i * 26
        cv2.putText(bgr, lbl, (bx - 18, y + 6), f, 0.5, (200, 200, 200), 1)
        cv2.rectangle(bgr, (bx, y - 8), (bx + 110, y + 6), (90, 90, 90), 1)
        cv2.rectangle(bgr, (bx, y - 8), (bx + int(110 * min(ph, 1.0)), y + 6),
                      (0, 200, 255), -1)
    return bgr
