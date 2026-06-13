"""Run the vision SpikingGRU predictor on the Intel AI Boost NPU via OpenVINO.

Pipeline: trained torch SpikingGRU --(traced ONNX, fixed 1x32x8)--> OpenVINO IR
--> compile on NPU. Validates that NPU output matches torch (same model, so the
0.84 closed-loop accuracy is preserved by construction) and benchmarks latency
on CPU / GPU(iGPU) / NPU so the real-time demo can offload inference off the CPU.

Exports:
  data/vision_snn.onnx       traced graph (logits-only)
  data/vision_snn_npu.xml    OpenVINO IR (+ .bin)
"""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from snn_models import SpikingGRU
import openvino as ov

CK = r"D:\cyberbone\data\vision_snn.pt"
ONNX = r"D:\cyberbone\data\vision_snn.onnx"
IR = r"D:\cyberbone\data\vision_snn_npu.xml"


class LogitsOnly(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
    def forward(self, x):
        return self.m(x)[0]


def load_torch():
    ck = torch.load(CK, map_location="cpu", weights_only=False)
    m = SpikingGRU(8, ck["n_cls"], hidden=ck["hidden"])
    m.load_state_dict(ck["state"]); m.eval()
    return LogitsOnly(m).eval(), ck["win"], ck["n_cls"]


def export_onnx(wrap, win):
    x = torch.randn(1, win, 8)
    torch.onnx.export(wrap, (x,), ONNX, opset_version=17,
                      input_names=["x"], output_names=["logits"], dynamo=False)


def bench(compiled, X, n_warm=10, n_iter=100):
    ireq = compiled.create_infer_request()
    for _ in range(n_warm):
        ireq.infer({0: X[0]})
    ts = []
    for i in range(n_iter):
        x = X[i % len(X)]
        t0 = time.perf_counter(); ireq.infer({0: x}); ts.append(time.perf_counter() - t0)
    ts = np.array(ts) * 1e3
    return ts


def main():
    wrap, win, n_cls = load_torch()
    print(f"model: win={win} n_cls={n_cls}")
    export_onnx(wrap, win); print("ONNX ->", ONNX)

    # validation/bench inputs (normalized-feature scale ~ N(0,1) per direct encoding)
    rng = np.random.default_rng(0)
    X = [rng.standard_normal((1, win, 8)).astype(np.float32) for _ in range(64)]
    with torch.no_grad():
        ref = np.stack([wrap(torch.from_numpy(x)).numpy()[0] for x in X])  # (64,7)
    ref_arg = ref.argmax(1)

    core = ov.Core()
    model = core.read_model(ONNX)
    ov.save_model(model, IR); print("IR   ->", IR)

    for dev in ["CPU", "GPU", "NPU"]:
        if dev not in core.available_devices:
            print(f"\n[{dev}] not available"); continue
        print(f"\n[{dev}] {core.get_property(dev, 'FULL_DEVICE_NAME')}")
        try:
            t0 = time.perf_counter()
            compiled = core.compile_model(model, dev)
            print(f"  compile {time.perf_counter()-t0:.1f}s")
            ireq = compiled.create_infer_request()
            outs = np.stack([list(ireq.infer({0: x}).values())[0][0] for x in X])
            max_abs = float(np.abs(outs - ref).max())
            arg_match = float((outs.argmax(1) == ref_arg).mean())
            ts = bench(compiled, X)
            print(f"  vs torch: max|d|={max_abs:.2e}  argmax match={arg_match*100:.1f}%")
            print(f"  latency: median {np.median(ts):.3f} ms  p95 {np.percentile(ts,95):.3f} ms"
                  f"  -> {1000/np.median(ts):.0f} infer/s")
        except Exception as e:
            print(f"  {dev} FAILED: {type(e).__name__}: {str(e)[:400]}")


if __name__ == "__main__":
    main()
