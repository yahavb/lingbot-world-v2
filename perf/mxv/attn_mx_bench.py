"""Upper bound for MX attention matmuls (docs/perf/MXFP8_VISION.md, ladder steps 3 and 4), one LNC2 logical core.

Per rank: H heads, Lq queries, Lk keys, d = 128. Each product for all H heads inside one compiled graph:
  P.V   bf16: P [Lq, Lk] @ V [Lk, d]
        MX:   ffn_mx.mm(P, Vq) with V^T [d, Lk] quantized ONCE (as a KV cache written in MX would be) and P quantized
              in the kernel every call (P is produced by the softmax each call; the quantize is the MX cost)
  Q.K^T bf16: Q [Lq, d] @ K^T
        MX:   ffn_mx.mm(Q padded d 128 -> 512, Kq) with K [Lk, d -> 512] quantized ONCE: contraction 128 padded to the
              MX 512, so MX issues as many matmul instructions as bf16 (no 4x) -- measured to confirm
The softmax itself is not included (bf16 and MX would share it). Error: rel-RMS vs fp32 CPU, worst head.
  NEURON_LOGICAL_NC_CONFIG=2 LINGBOT_MX_FAST_DMA=1 python3 perf/mxv/attn_mx_bench.py
Env: SHAPES "H,Lq,Lk;..." , REPS, OUT
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from kernels import ffn_mx  # noqa: E402

REPS = int(os.environ.get("REPS", "20"))
DEV = torch.device("neuron:0")
bf = torch.bfloat16
D = 128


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


def worst_rel(ys, refs):
    return max(((y.float().cpu()[:, :r.shape[1]] - r).norm() / r.norm()).item() for y, r in zip(ys, refs))


def run(H, Lq, Lk):
    torch._dynamo.reset()
    g = torch.Generator().manual_seed(0)
    P = [torch.softmax(torch.randn(Lq, Lk, generator=g) * 2, -1).to(bf) for _ in range(H)]
    V = [torch.randn(Lk, D, generator=g).to(bf) for _ in range(H)]
    Q = [torch.randn(Lq, D, generator=g).to(bf) for _ in range(H)]
    K = [torch.randn(Lk, D, generator=g).to(bf) for _ in range(H)]
    row = dict(H=H, Lq=Lq, Lk=Lk, d=D)
    Pd, Vd, Qd, Kd = ([t.to(DEV) for t in ts] for ts in (P, V, Q, K))

    # P.V
    refs = [p.float() @ v.float() for p, v in zip(P, V)]
    f = torch.compile(lambda *a: tuple(a[i] @ a[H + i] for i in range(H)), backend="neuron", fullgraph=True,
                      dynamic=False)
    us, y = bench(f, *Pd, *Vd)
    row.update(pv_bf16_us=round(us, 1), pv_bf16_rel=round(worst_rel(y, refs), 5))
    vq = [t for v in Vd for t in ffn_mx.prequantize_small(v.t().contiguous())]
    f = torch.compile(lambda *a: tuple(ffn_mx.mm(a[i], a[H + 2 * i], a[H + 2 * i + 1]) for i in range(H)),
                      backend="neuron", fullgraph=True, dynamic=False)
    us, y = bench(f, *Pd, *vq)
    row.update(pv_mx_us=round(us, 1), pv_mx_rel=round(worst_rel(y, refs), 5),
               pv_speedup=round(row["pv_bf16_us"] / us, 3))

    # Q.K^T
    refs = [q.float() @ k.float().t() for q, k in zip(Q, K)]
    f = torch.compile(lambda *a: tuple(a[i] @ a[H + i].t() for i in range(H)), backend="neuron", fullgraph=True,
                      dynamic=False)
    us, y = bench(f, *Qd, *Kd)
    row.update(qk_bf16_us=round(us, 1), qk_bf16_rel=round(worst_rel(y, refs), 5))
    Qp = [F.pad(q, (0, 512 - D)).contiguous() for q in Qd]
    kq = [t for k in Kd for t in ffn_mx.prequantize_weight(F.pad(k, (0, 512 - D)).contiguous())]
    fm = torch.compile(lambda *a: tuple(ffn_mx.mm(a[i], a[H + 2 * i], a[H + 2 * i + 1]) for i in range(H)),
                       backend="neuron", fullgraph=True, dynamic=False)
    us, y = bench(fm, *Qp, *kq)
    row.update(qk_mx_us=round(us, 1), qk_mx_rel=round(worst_rel(y, refs), 5),
               qk_speedup=round(row["qk_bf16_us"] / us, 3))
    print("[attn] " + json.dumps(row), flush=True)
    if os.environ.get("OUT"):
        with open(os.environ["OUT"], "a") as fo:
            fo.write(json.dumps(row) + "\n")


def main():
    # LingBot 480 4 chips: 10 heads / rank, 1088 queries, 1 and 4 chunks of keys; 720p 4 chips: 2656 queries, 10752 keys
    spec = os.environ.get("SHAPES", "10,1088,4352;10,1088,17408;10,2656,10752")
    for s in spec.split(";"):
        try:
            run(*(int(v) for v in s.split(",")))
        except Exception as e:  # noqa: BLE001
            print(f"[attn] {s} FAILED {type(e).__name__}: {str(e)[:400]}", flush=True)


if __name__ == "__main__":
    main()
