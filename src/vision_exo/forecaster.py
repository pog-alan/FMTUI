"""Self-supervised ONLINE forecaster: predict the kinematic feature vector H
frames ahead from a short window of the captured skeleton, and train live on the
error once the real future arrives (no human labels -- the target is free, it is
just what actually happened H frames later).

Model: the project SpikingGRU reused as a regressor (output dim = n_feat, MSE
loss) so the online learner stays on the SNN theme. Kept tiny (short window,
small hidden) so a forward + backward fits inside a 30 fps frame on CPU.

Mechanics (delayed-target SGD):
  frame n : predict y_hat(n -> n+H) from the window; enqueue (window, due=n+H)
  frame m : any pending whose due==m has matured -> its target (the features now)
            is known -> recompute prediction, MSE, backward, Adam step.
"""
from __future__ import annotations
from collections import deque
import numpy as np
import torch

from snn_models import SpikingGRU


class OnlineForecaster:
    def __init__(self, n_feat=8, win=16, hidden=32, horizon_frames=12, lr=5e-3):
        self.model = SpikingGRU(n_feat, n_feat, hidden=hidden)   # regression head
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.win, self.H, self.n_feat, self.hidden = win, max(1, int(horizon_frames)), n_feat, hidden
        self.buf = deque(maxlen=win)
        self.pending = deque()                 # (x_norm[1,win,nf], due_frame)
        self.mu = np.zeros(n_feat, np.float32)
        self.var = np.ones(n_feat, np.float32)
        self.frame = 0
        self.loss_ema = None
        self.steps = 0

    def set_horizon(self, frames):
        self.H = max(1, int(frames))

    # running standardisation (EMA) -- online, no offline pass over the data
    def _update_stats(self, f):
        a = 0.02
        self.mu = (1 - a) * self.mu + a * f
        self.var = (1 - a) * self.var + a * (f - self.mu) ** 2

    def _std(self):
        return np.sqrt(self.var) + 1e-3

    def _norm(self, arr):
        return ((arr - self.mu) / self._std()).astype(np.float32)

    def _denorm(self, arr):
        return arr * self._std() + self.mu

    def step(self, feat, train=True):
        """feat: (n_feat,) raw current features.
        Returns (pred_future_raw | None, loss_ema | None)."""
        feat = np.asarray(feat, np.float32)
        self.frame += 1
        self._update_stats(feat)
        self.buf.append(feat)

        # --- supervise matured predictions ---
        if train:
            target = torch.from_numpy(self._norm(feat))[None]
            while self.pending and self.pending[0][1] <= self.frame:
                x_norm, _ = self.pending.popleft()
                pred = self.model(x_norm)[0]
                loss = torch.mean((pred - target) ** 2)
                self.opt.zero_grad(); loss.backward(); self.opt.step()
                lv = float(loss.detach()); self.steps += 1
                self.loss_ema = lv if self.loss_ema is None else 0.9 * self.loss_ema + 0.1 * lv

        # --- live prediction for display + enqueue for future supervision ---
        pred_raw = None
        if len(self.buf) == self.win:
            x = torch.from_numpy(self._norm(np.stack(self.buf))[None])
            with torch.no_grad():
                yhat = self.model(x)[0].numpy()[0]
            pred_raw = self._denorm(yhat)
            if train:
                self.pending.append((x, self.frame + self.H))
        return pred_raw, self.loss_ema

    def save(self, path):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({"state": self.model.state_dict(), "mu": self.mu, "var": self.var,
                    "win": self.win, "hidden": self.hidden, "H": self.H,
                    "n_feat": self.n_feat, "steps": self.steps}, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("hidden") != self.hidden or ck.get("win") != self.win:
            raise ValueError(f"arch mismatch: file win/hidden={ck.get('win')}/{ck.get('hidden')}"
                             f" vs {self.win}/{self.hidden}")
        self.model.load_state_dict(ck["state"])
        self.mu = np.asarray(ck["mu"], np.float32); self.var = np.asarray(ck["var"], np.float32)
        self.H = int(ck.get("H", self.H)); self.steps = int(ck.get("steps", 0))
        self.pending.clear()                       # stale due-frames from another run
