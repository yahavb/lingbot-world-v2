"""Shared activation quantize for q / k / v (MXFP8_VISION.md): 3 x ffn_mx.mm(x, Wi) (each quantizes x) vs
ffn_mx.quant_act(x) once + 3 x ffn_mx.mm_qq. One LNC2 core, in one compiled graph each. Env SHAPES "M,K,N,R;...".
"""
import json, os, sys, time
import torch
import torch_neuronx  # noqa: F401
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kernels import ffn_mx  # noqa: E402
DEV = torch.device("neuron:0")
REPS = int(os.environ.get("REPS", "20"))


def bench(fn, *a):
    for _ in range(3):
        y = fn(*a)
    torch.neuron.synchronize()
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(REPS):
            y = fn(*a)
        torch.neuron.synchronize()
        ts.append((time.perf_counter() - t0) / REPS * 1e6)
    return min(ts), y


def run(M, K, N, R):
    torch._dynamo.reset()
    g = torch.Generator().manual_seed(0)
    x = torch.randn(M, K, generator=g).to(torch.bfloat16)
    ws = [(torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16) for _ in range(R)]
    refs = [x.float() @ w.float().t() for w in ws]
    xd = x.to(DEV)
    q = [t for w in ws for t in ffn_mx.prequantize_weight(w.to(DEV))]
    rel = lambda ys: max(((y.float().cpu() - r).norm() / r.norm()).item() for y, r in zip(ys, refs))
    fa = torch.compile(lambda a, *t: tuple(ffn_mx.mm(a, t[2 * i], t[2 * i + 1]) for i in range(R)),
                       backend="neuron", fullgraph=True, dynamic=False)
    ua, ya = bench(fa, xd, *q)

    def shared(a, *t):
        s, d = ffn_mx.quant_act(a)
        return tuple(ffn_mx.mm_qq(d, s, t[2 * i], t[2 * i + 1]) for i in range(R))
    fb = torch.compile(shared, backend="neuron", fullgraph=True, dynamic=False)
    ub, yb = bench(fb, xd, *q)
    row = dict(M=M, K=K, N=N, R=R, per_call_quant_us=round(ua, 1), shared_quant_us=round(ub, 1),
               speedup=round(ua / ub, 3), rel_per_call=round(rel(ya), 5), rel_shared=round(rel(yb), 5))
    print("[sq] " + json.dumps(row), flush=True)
    if os.environ.get("OUT"):
        open(os.environ["OUT"], "a").write(json.dumps(row) + "\n")


for s in os.environ.get("SHAPES", "1088,5120,1280,3;544,5120,1280,3;2720,5120,1280,3").split(";"):
    try:
        run(*(int(v) for v in s.split(",")))
    except Exception as e:  # noqa: BLE001
        print(f"[sq] {s} FAILED {type(e).__name__}: {str(e)[:600]}", flush=True)
