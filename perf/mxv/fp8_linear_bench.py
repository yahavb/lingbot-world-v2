"""bf16 vs scaled FP8 (kernels/fp8_mm.py, trn2 double_row) Linear at the linear_bench.py shapes (docs/perf/MXFP8_TRN2.md).

Per shape, inside one compiled graph each (R matmuls with their own inputs, best of 3 x REPS): bf16 x @ W^T;
fp8v2 = kernels/fp8_mm.mm2 (activation quantize inside the kernel: what a model pays); V1=1 adds fp8 = the v1
kernel with the quantize + transpose in XLA. Error: rel-RMS vs an fp32 CPU matmul. Ceilings per LNC2 core: trn2 spec 667 TF/s bf16 / 1299 FP8 per
chip of 8 physical cores -> 166.8 / 333.6 TF/s (override PEAK_BF16 / PEAK_FP8).
  UNSAFE_FP8FNCAST=1 NEURON_CC_FLAGS=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3 NEURON_LOGICAL_NC_CONFIG=2 \
    python3 perf/mxv/fp8_linear_bench.py      Env: SET, R (4), REPS (20), OUT
"""
import json
import os
import sys

import torch
import torch_neuronx  # noqa: F401

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kernels import fp8_mm  # noqa: E402
from linear_bench import SHAPES, bench, rel, R, DEV, LNC  # noqa: E402

PEAK_BF16 = float(os.environ.get("PEAK_BF16", 667.0 / 8 * LNC))
PEAK_FP8 = float(os.environ.get("PEAK_FP8", 1299.0 / 8 * LNC))


def run(name, M, K, N):
    """R matmuls per graph, each with ITS OWN activation x_i (with one shared x, XLA quantizes it once for all R and
    the in-graph quantize looks R times cheaper than in a model). K is padded to 256 outside the timed graphs (as the
    model pads it, and as linear_bench pads MX to 512)."""
    torch._dynamo.reset()
    g = torch.Generator().manual_seed(0)
    xs = [torch.randn(M, K, generator=g).to(torch.bfloat16) for _ in range(R)]
    ws = [(torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16) for _ in range(R)]
    refs = [x.float() @ w.float().t() for x, w in zip(xs, ws)]
    xd, wd = [x.to(DEV) for x in xs], [w.to(DEV) for w in ws]
    fl = 2 * M * K * N
    f_bf = torch.compile(lambda *a: tuple(a[i] @ a[R + i].t() for i in range(R)), backend="neuron", fullgraph=True,
                         dynamic=False)
    bf_us, _, ybf = bench(f_bf, *xd, *wd)
    row = dict(name=name, M=M, K=K, N=N, lnc=LNC, r=R, bf16_us=round(bf_us, 1),
               bf16_pct_peak=round(100 * fl / bf_us / 1e6 / PEAK_BF16, 1),
               bf16_rel=round(max(rel(y, r) for y, r in zip(ybf, refs)), 5),
               knobs={k: v for k, v in os.environ.items() if k.startswith("FP8_V3")})
    q = [fp8_mm.prequantize_weight(w) for w in ws]
    flat = [t.to(DEV) for pair in q for t in pair]
    xk = [fp8_mm._pad_to(x, 1, fp8_mm.K_ALIGN) for x in xd]
    for tag, fn in (("fp8", fp8_mm.mm), ("fp8v2", fp8_mm.mm2), ("fp8v4", fp8_mm.mm4)):
        if os.environ.get({"fp8": "V1", "fp8v2": "V2", "fp8v4": "V4"}[tag], "0" if tag == "fp8" else "1") != "1":
            continue
        f = torch.compile(lambda *a, fn=fn: tuple(fn(a[i], a[R + 2 * i], a[R + 2 * i + 1]) for i in range(R)),
                          backend="neuron", fullgraph=True, dynamic=False)
        try:
            us, _, ys = bench(f, *xk, *flat)
            row.update({f"{tag}_us": round(us, 1), f"speedup_{tag}": round(bf_us / us, 3),
                        f"{tag}_pct_peak": round(100 * fl / us / 1e6 / PEAK_FP8, 1),
                        f"{tag}_rel": round(max(rel(y[:M], r) for y, r in zip(ys, refs)), 5)})
        except Exception as e:  # noqa: BLE001
            row[f"{tag}_err"] = f"{type(e).__name__}: {str(e)[:300]}"
    print("[f8] " + json.dumps(row), flush=True)
    if os.environ.get("OUT"):
        with open(os.environ["OUT"], "a") as f:
            f.write(json.dumps(row) + "\n")


def main():
    sel = os.environ.get("SET", "all")
    pick = [s for s in SHAPES if sel == "all" or s[0].startswith(sel) or s[0] in sel.split(",")]
    print(f"[f8] LNC{LNC} peak bf16 {PEAK_BF16:.1f} TF/s, FP8 {PEAK_FP8:.1f} TF/s per logical core; R={R}")
    for s in pick:
        run(*s)


if __name__ == "__main__":
    main()
