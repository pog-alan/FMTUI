"""Baseline sequence models for Task A. Param budget ~0.1-0.5 M (plan 4.2)."""
import torch
import torch.nn as nn


class GRUNet(nn.Module):
    def __init__(self, c_in, n_cls, hidden=128, layers=1):
        super().__init__()
        self.rnn = nn.GRU(c_in, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, n_cls)

    def forward(self, x):                       # x: (B, T, C)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class LSTMNet(nn.Module):
    def __init__(self, c_in, n_cls, hidden=128, layers=1):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, layers, batch_first=True)
        self.head = nn.Linear(hidden, n_cls)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class _TCNBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, drop=0.2):
        super().__init__()
        pad = (k - 1) * dilation                # causal padding
        self.conv1 = nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation)
        self.pad = pad
        self.drop = nn.Dropout(drop)
        self.relu = nn.ReLU()
        self.down = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else None

    def _crop(self, x):                          # remove right padding -> causal
        return x[..., :-self.pad] if self.pad else x

    def forward(self, x):
        y = self.drop(self.relu(self._crop(self.conv1(x))))
        y = self.drop(self.relu(self._crop(self.conv2(y))))
        res = x if self.down is None else self.down(x)
        return self.relu(y + res)


class TCN(nn.Module):
    def __init__(self, c_in, n_cls, ch=64, levels=4, k=5):
        super().__init__()
        blocks, c = [], c_in
        for i in range(levels):
            blocks.append(_TCNBlock(c, ch, k, dilation=2 ** i))
            c = ch
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Linear(ch, n_cls)

    def forward(self, x):                         # x: (B, T, C)
        y = self.tcn(x.transpose(1, 2))           # -> (B, ch, T)
        return self.head(y[..., -1])              # last timestep


def build(name, c_in, n_cls):
    name = name.lower()
    if name == "gru":
        return GRUNet(c_in, n_cls, hidden=128)
    if name == "lstm":
        return LSTMNet(c_in, n_cls, hidden=128)
    if name == "tcn":
        return TCN(c_in, n_cls, ch=64, levels=4, k=5)
    raise ValueError(name)
