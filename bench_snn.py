"""Benchmark: GRU baseline vs Spiking net (LIF + surrogate gradient) on CPU.

Workload mirrors the plan's Task A (locomotion mode classification):
  input  : 16 channels (8 EMG envelope + 8 IMU), T=200 timesteps, 8 classes
  models : ~0.2M params, matching the plan's 0.1-0.5M budget
Measures training iterations/sec and single-sample inference latency.
"""
import time
import torch
import torch.nn as nn

import snntorch as snn
from snntorch import surrogate

torch.manual_seed(0)

BATCH = 64
T = 200          # timesteps per window
C_IN = 16        # input channels
N_CLS = 8
HIDDEN = 220
TRAIN_ITERS = 20
DEVICE = "cpu"

x = torch.randn(BATCH, T, C_IN)
y = torch.randint(0, N_CLS, (BATCH,))


class GRUBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(C_IN, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, N_CLS)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1])


class SpikingNet(nn.Module):
    """2-layer LIF network unrolled over T with surrogate gradient."""
    def __init__(self):
        super().__init__()
        grad = surrogate.fast_sigmoid()
        self.fc1 = nn.Linear(C_IN, HIDDEN)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=grad)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=grad)
        self.fc3 = nn.Linear(HIDDEN, N_CLS)
        self.lif3 = snn.Leaky(beta=0.9, spike_grad=grad)

    def forward(self, x):
        m1 = self.lif1.init_leaky()
        m2 = self.lif2.init_leaky()
        m3 = self.lif3.init_leaky()
        spk_sum = 0
        for t in range(x.shape[1]):
            s1, m1 = self.lif1(self.fc1(x[:, t]), m1)
            s2, m2 = self.lif2(self.fc2(s1), m2)
            s3, m3 = self.lif3(self.fc3(s2), m3)
            spk_sum = spk_sum + s3
        return spk_sum  # spike-count readout


def bench_train(model, name):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossfn = nn.CrossEntropyLoss()
    n_params = sum(p.numel() for p in model.parameters())
    # warmup
    for _ in range(3):
        opt.zero_grad()
        lossfn(model(x), y).backward()
        opt.step()
    t0 = time.perf_counter()
    for _ in range(TRAIN_ITERS):
        opt.zero_grad()
        lossfn(model(x), y).backward()
        opt.step()
    dt = (time.perf_counter() - t0) / TRAIN_ITERS
    # single-sample inference latency
    model.eval()
    x1 = x[:1]
    with torch.no_grad():
        for _ in range(3):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(20):
            model(x1)
        inf = (time.perf_counter() - t0) / 20
    model.train()
    print(f"{name:14s} params={n_params/1e3:6.0f}k  "
          f"train: {dt*1000:7.1f} ms/iter (batch={BATCH})  "
          f"infer(1 window, T={T}): {inf*1000:6.1f} ms")
    return dt


print(f"torch {torch.__version__}, threads={torch.get_num_threads()}, device={DEVICE}")
dt_gru = bench_train(GRUBaseline(), "GRU baseline")
dt_snn = bench_train(SpikingNet(), "Spiking (LIF)")

# epoch projection: ENABL3S-scale ~= 50k windows -> 782 batches of 64
n_batches = 50_000 // BATCH
print(f"\nProjected epoch time @50k windows ({n_batches} batches):")
print(f"  GRU baseline : {dt_gru*n_batches/60:5.1f} min")
print(f"  Spiking (LIF): {dt_snn*n_batches/60:5.1f} min")
