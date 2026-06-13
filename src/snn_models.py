"""Spiking recurrent network (LIF + surrogate gradient) for Task A.

Architecture (the "Spiking GRU" family for M2 preliminary validation):
  fc1 -> RLeaky (recurrent LIF, gives sequence memory)
  fc2 -> Leaky  (LIF)
  fc3 -> spike-count readout (membrane-free, accumulates logits over time)

forward() returns (logits, stats) where stats carries per-layer spike totals so
the caller can compute firing rate, SynOps, and an energy estimate (H3).

SynOps accounting (event-driven cost):
  fc2: every presynaptic spike from layer-1 fans out to `hidden` neurons
       -> SynOps_fc2 = spikes_l1 * hidden
  fc3: SynOps_fc3 = spikes_l2 * n_cls
  fc1: input-dependent. For spike inputs (rate/delta) it is event-driven
       (spikes_in * hidden); for analog 'direct' it is dense (handled by caller).
"""
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class SpikingGRU(nn.Module):
    def __init__(self, c_in, n_cls, hidden=128, beta=0.9):
        super().__init__()
        grad = surrogate.fast_sigmoid()
        self.hidden = hidden
        self.n_cls = n_cls
        self.fc1 = nn.Linear(c_in, hidden)
        self.lif1 = snn.RLeaky(beta=beta, linear_features=hidden, spike_grad=grad)
        self.fc2 = nn.Linear(hidden, hidden)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=grad)
        self.fc3 = nn.Linear(hidden, n_cls)

    def forward(self, x):                          # x: (B, T, C_in)
        B, T, _ = x.shape
        spk1, mem1 = self.lif1.init_rleaky()
        mem2 = self.lif2.init_leaky()
        out = torch.zeros(B, self.n_cls, device=x.device)
        s1_tot = x.new_zeros(())                    # detached spike totals (measurement)
        s2_tot = x.new_zeros(())
        in_spk_tot = x.new_zeros(())
        rate_diff = x.new_zeros(())                 # differentiable spike sum (for penalty)
        is_spike_input = torch.all((x == 0) | (x == 1))
        for t in range(T):
            xt = x[:, t]
            spk1, mem1 = self.lif1(self.fc1(xt), spk1, mem1)
            spk2, mem2 = self.lif2(self.fc2(spk1), mem2)
            out = out + self.fc3(spk2)
            rate_diff = rate_diff + spk1.sum() + spk2.sum()
            s1_tot = s1_tot + spk1.detach().sum()
            s2_tot = s2_tot + spk2.detach().sum()
            if is_spike_input:
                in_spk_tot = in_spk_tot + xt.detach().sum()
        logits = out / T
        mean_rate = rate_diff / (B * T * 2 * self.hidden)   # differentiable, in [0,1]
        stats = {
            "spikes_l1": float(s1_tot),            # presyn spikes into fc2
            "spikes_l2": float(s2_tot),            # presyn spikes into fc3
            "in_spikes": float(in_spk_tot),        # presyn spikes into fc1 (0 if analog)
            "is_spike_input": bool(is_spike_input),
            "B": B, "T": T,
        }
        return logits, stats, mean_rate


def synops_and_rate(stats, c_in, hidden, n_cls):
    """Per-inference SynOps and mean firing rate from accumulated spike totals."""
    B, T = stats["B"], stats["T"]
    s1, s2, sin = stats["spikes_l1"], stats["spikes_l2"], stats["in_spikes"]
    # recurrent fc1 also fans hidden->hidden each spike; count it when recurrent
    syn_fc2 = s1 * hidden
    syn_fc3 = s2 * n_cls
    syn_rec = s1 * hidden                           # RLeaky recurrent weights
    if stats["is_spike_input"]:
        syn_fc1 = sin * hidden
    else:
        syn_fc1 = B * T * c_in * hidden             # dense analog input layer
    total_syn = (syn_fc1 + syn_fc2 + syn_fc3 + syn_rec) / B   # per inference
    # mean firing rate across the two LIF layers
    rate = (s1 + s2) / (B * T * 2 * hidden)
    return total_syn, float(rate)


def gru_macs(c_in, hidden, n_cls, T):
    """MACs per inference for the dense GRU baseline."""
    per_step = 3 * (c_in * hidden + hidden * hidden)  # 3 gates
    return T * per_step + hidden * n_cls
