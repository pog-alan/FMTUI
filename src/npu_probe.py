"""Probe: can the trained vision SpikingGRU be exported to ONNX as-is?
Tests whether snntorch's custom surrogate autograd.Function blocks tracing.
Inference-only wrapper returns logits only (drops the stats dict / mean_rate)."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snn_models import SpikingGRU

CK = r"D:\cyberbone\data\vision_snn.pt"
ONNX = r"D:\cyberbone\data\vision_snn.onnx"


class LogitsOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        logits, _, _ = self.m(x)
        return logits


def main():
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    m = SpikingGRU(8, ck["n_cls"], hidden=ck["hidden"])
    m.load_state_dict(ck["state"]); m.eval()
    wrap = LogitsOnly(m).eval()
    x = torch.randn(1, ck["win"], 8)
    with torch.no_grad():
        ref = wrap(x)
    print("torch forward OK, logits", tuple(ref.shape))

    print("\n--- attempt 1: legacy torch.onnx.export (TorchScript trace) ---")
    try:
        torch.onnx.export(wrap, (x,), ONNX, opset_version=17,
                          input_names=["x"], output_names=["logits"], dynamo=False)
        print("LEGACY EXPORT OK ->", ONNX)
        return
    except Exception as e:
        print("legacy failed:", type(e).__name__, str(e)[:300])

    print("\n--- attempt 2: dynamo exporter ---")
    try:
        torch.onnx.export(wrap, (x,), ONNX, dynamo=True)
        print("DYNAMO EXPORT OK ->", ONNX)
    except Exception as e:
        print("dynamo failed:", type(e).__name__, str(e)[:300])


if __name__ == "__main__":
    main()
