"""bf16 vs MXFP8 Linear at the per-rank shapes of LingBot-World v2, Odyssey O3 and LTX-2 (docs/perf/MXFP8_VISION.md).

Each (model, layer, M, K, N) is timed both ways INSIDE one compiled graph (torch.compile backend="neuron",
fullgraph): R independent matmuls back to back (R different weights, so nothing is shared or folded), us per
matmul = graph time / R. This is how the DiT block runs them; a single eager call would mostly time the launch.
  bf16: x @ W^T (neuronx-cc's own matmul)
  mx:   kernels/ffn_mx.mm (nkilib matmul_mxfp8, weight quantized ONCE outside the timed graph, activation
        quantized inside the kernel every call); honours LINGBOT_MX_FAST_DMA / LINGBOT_MX_TUNED / LINGBOT_MX_NSHARD.
K is zero-padded to 512 for MX as the model pads it (the padded FLOPs are not counted).
Ceilings (per logical core, from the MXFP8_O3.md instruction probe: bf16 MATMUL 224.5 ns for 128x128x512,
MATMUL_MX 222.9 ns for 4x that): bf16 74.7 TF/s per physical core, MX 4x. LNC2 = 2 physical cores.
Prints one line per shape: us bf16, us mx, speedup, % of each ceiling, the worst rel-RMS error vs fp32 (CPU) over the R outputs.

  NEURON_LOGICAL_NC_CONFIG=2 LINGBOT_MX_FAST_DMA=1 python3 perf/mxv/linear_bench.py
Env: SET (all | lbw | o3 | ltx | comma list of names), R (4), REPS (20), OUT (jsonl path, optional)
"""
import json
import math
import os
import sys
import time

import torch
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kernels import ffn_mx  # noqa: E402

LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
R = int(os.environ.get("R", "4"))
REPS = int(os.environ.get("REPS", "20"))
DEV = torch.device("neuron:0")
PEAK_BF16 = 128 * 128 * 512 * 2 / 224.5e-9 * LNC / 1e12     # TF/s per logical core
PEAK_MX = 4 * PEAK_BF16


def _pad32(m):
    return -(-m // 32) * 32


# (name, M, K, N). LingBot / O3: Wan 14B block (dim 5120, 40 heads, ffn 13824), TP4; tokens per 3-frame chunk:
# 480x768 4320, 720p 10800; M = tokens / CP padded to 32 (LINGBOT_TOKEN_PAD=32). O3 720p TP4 x CP8 = lbw 720p CP8.
# LTX-2 video stream (dim 4096, 32 heads x 128, ffn 16384), TP only (M = all video tokens of a pass).
SHAPES = []
for res, tok in (("480", 4320), ("720", 10800)):
    for chips, cp in ((4, 4), (8, 8)):
        m = _pad32(tok // cp)
        tag = f"lbw{res}_c{chips}"
        SHAPES += [(f"{tag}_qkv3", m, 5120, 3840), (f"{tag}_q", m, 5120, 1280), (f"{tag}_o", m, 1280, 5120),
                   (f"{tag}_ffn_up", m, 5120, 3456), (f"{tag}_ffn_down", m, 3456, 5120)]
for res, tok in (("480", 5760), ("720", 14080)):
    for chips, tp in ((4, 4), (8, 8)):
        tag = f"ltx{res}_c{chips}"
        SHAPES += [(f"{tag}_qkv3", tok, 4096, 3 * 4096 // tp), (f"{tag}_o", tok, 4096 // tp, 4096),
                   (f"{tag}_ffn_up", tok, 4096, 16384 // tp), (f"{tag}_ffn_down", tok, 16384 // tp, 4096)]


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
        ts.append((time.perf_counter() - t0) / REPS / R * 1e6)
    return min(ts), max(ts), y


def rel(y, ref):
    y = y.float().cpu()[:, :ref.shape[1]]
    return ((y - ref).norm() / ref.norm()).item()


def run(name, M, K, N):
    torch._dynamo.reset()   # one fresh graph pair per shape (the shared lambdas otherwise hit the recompile limit)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(M, K, generator=g).to(torch.bfloat16)
    ws = [(torch.randn(N, K, generator=g) * 0.02).to(torch.bfloat16) for _ in range(R)]
    refs = [x.float() @ w.float().t() for w in ws]
    ref = refs[0]
    xd, wd = x.to(DEV), [w.to(DEV) for w in ws]
    fl = 2 * M * K * N

    f_bf = torch.compile(lambda a, *w: tuple(a @ wi.t() for wi in w), backend="neuron", fullgraph=True, dynamic=False)
    bf_us, bf_hi, ybf = bench(f_bf, xd, *wd)

    kp = -(-K // ffn_mx.K_ALIGN) * ffn_mx.K_ALIGN
    mx_err = None
    try:   # MX=0 (or a platform without MXFP8, e.g. trn2) -> the bf16 row alone, MX fields null
        if os.environ.get("MX", "1") != "1":
            raise RuntimeError("MX=0")
        xp = torch.nn.functional.pad(xd, (0, kp - K)) if kp != K else xd
        q = [ffn_mx.prequantize_weight(torch.nn.functional.pad(w, (0, kp - K)) if kp != K else w) for w in wd]
        flat = [t for d_s in q for t in d_s]
        f_mx = torch.compile(lambda a, *t: tuple(ffn_mx.mm(a, t[2 * i], t[2 * i + 1]) for i in range(R)),
                             backend="neuron", fullgraph=True, dynamic=False)
        mx_us, mx_hi, ymx = bench(f_mx, xp, *flat)
    except Exception as e:  # noqa: BLE001
        mx_err = f"{type(e).__name__}: {str(e)[:200]}"
        mx_us = mx_hi = float("nan"); ymx = None
    row = dict(name=name, M=M, K=K, N=N, Kpad=kp, lnc=LNC, bf16_us=round(bf_us, 1), bf16_us_max=round(bf_hi, 1),
               mx_us=round(mx_us, 1), mx_us_max=round(mx_hi, 1), speedup=round(bf_us / mx_us, 3),
               bf16_pct_peak=round(100 * fl / bf_us / 1e6 / PEAK_BF16, 1),
               mx_pct_peak=round(100 * fl / mx_us / 1e6 / PEAK_MX, 1),
               mx_pct_bf16_peak=round(100 * fl / mx_us / 1e6 / PEAK_BF16, 1),
               bf16_rel=round(max(rel(y, r) for y, r in zip(ybf, refs)), 5),
               mx_rel=None if ymx is None else round(max(rel(y, r) for y, r in zip(ymx, refs)), 5), mx_err=mx_err,
               cc_flags=os.environ.get("NEURON_CC_FLAGS", ""),
               fast_dma=os.environ.get("LINGBOT_MX_FAST_DMA", "0"), tuned=os.environ.get("LINGBOT_MX_TUNED", "0"),
               nshard=os.environ.get("LINGBOT_MX_NSHARD", ""))
    print("[lin] " + json.dumps(row), flush=True)
    if os.environ.get("OUT"):
        with open(os.environ["OUT"], "a") as f:
            f.write(json.dumps(row) + "\n")


def main():
    sel = os.environ.get("SET", "all")
    skip = set(os.environ.get("SKIP", "").split(","))
    pick = [s for s in SHAPES if s[0] not in skip]
    pick = [s for s in pick if sel == "all" or s[0].startswith(sel) or s[0] in sel.split(",")]
    print(f"[lin] LNC{LNC} peak bf16 {PEAK_BF16:.1f} TF/s, MX {PEAK_MX:.1f} TF/s per logical core; R={R} REPS={REPS}")
    for s in pick:
        try:
            run(*s)
        except Exception as e:  # noqa: BLE001 -- record and continue the sweep
            print(f"[lin] {s[0]} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
