"""Three input encodings for the SNN ablation (plan 4.1).

All operate on RAW windows (B, T, C) and return (B, T, C_out):

  direct : z-scored analog values; the network's first Linear layer acts as a
           learned encoder. Control group. C_out = C.
  rate   : envelope -> rate (Bernoulli) spikes. |x| normalised per channel to a
           spike probability. EMG energy is what matters, so abs-rectify. C_out = C.
  delta  : threshold-on-change event coding, positive/negative channels. Most
           sparse, most "event-driven". C_out = 2C.

Normalisation stats are fit on TRAINING windows only and reused for val/test.
"""
import numpy as np
import torch


class EncStats:
    """Per-channel stats fit on raw training windows (M, T, C)."""
    def __init__(self, Xtrain_raw):
        flat = Xtrain_raw.reshape(-1, Xtrain_raw.shape[-1])
        self.mu = flat.mean(0).astype(np.float32)
        self.sd = (flat.std(0) + 1e-6).astype(np.float32)
        # 99th percentile of |x| for rate normalisation (robust to spikes)
        self.absp99 = (np.percentile(np.abs(flat), 99, axis=0) + 1e-6).astype(np.float32)
        # std of the per-step temporal difference, for delta thresholds
        d = np.diff(Xtrain_raw, axis=1).reshape(-1, Xtrain_raw.shape[-1])
        self.dstd = (d.std(0) + 1e-6).astype(np.float32)


def encode(x, kind, stats: EncStats, delta_k=1.0, generator=None):
    """x: torch.Tensor (B, T, C) raw. Returns (B, T, C_out) on same device."""
    dev = x.device
    mu = torch.from_numpy(stats.mu).to(dev)
    if kind == "direct":
        sd = torch.from_numpy(stats.sd).to(dev)
        return (x - mu) / sd

    if kind == "rate":
        absp99 = torch.from_numpy(stats.absp99).to(dev)
        p = torch.clamp(x.abs() / absp99, 0.0, 1.0)
        return torch.bernoulli(p, generator=generator)

    if kind == "delta":
        th = delta_k * torch.from_numpy(stats.dstd).to(dev)
        d = torch.zeros_like(x)
        d[:, 1:] = x[:, 1:] - x[:, :-1]
        pos = (d > th).float()
        neg = (d < -th).float()
        return torch.cat([pos, neg], dim=-1)        # (B, T, 2C)

    raise ValueError(kind)


def c_out(kind, c_in):
    return 2 * c_in if kind == "delta" else c_in
