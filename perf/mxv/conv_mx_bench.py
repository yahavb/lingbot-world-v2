"""Upper bound for MX VAE convolutions (docs/perf/MXFP8_VISION.md section 4, ladder step 5).

A causal 3x3x3 conv C -> CO over a per-rank tile [C, T, H, W] is the GEMM y[P, CO] = X[P, 27*C] @ W[27*C, CO]
(P = T*H*W output positions, X = im2col of the padded input). This times, on one LNC2 logical core, inside one
compiled graph each:
  conv_bf16: F.conv3d on the padded buffer (neuronx-cc's conv), the stock path
  nki_bf16:  kernels/vae_head_conv.head_conv (the shipped flat-shift NKI conv, 27 taps x C/128 matmuls)
  gemm_bf16: X @ W with X prebuilt (im2col OUTSIDE the timer)
  gemm_mx:   kernels/ffn_mx.mm on the same X (weights quantized once, X quantized in the kernel every call),
             K padded to 512 and CO padded to 128
The two GEMM rows exclude the im2col build, so gemm_mx is the BEST an MX conv can do with nkilib's matmul_mxfp8:
if it does not beat nki_bf16, an implicit-GEMM MX conv cannot either. im2col_us times the build alone.
Error: rel-RMS vs an fp32 CPU conv3d.

  NEURON_LOGICAL_NC_CONFIG=2 LINGBOT_MX_FAST_DMA=1 python3 perf/mxv/conv_mx_bench.py
Env: SHAPES "C,T,H,W,CO;..." (default: stage-3 96 -> 96 and stage-2 192 -> 192 at the 16-rank tile), REPS, OUT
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

LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
REPS = int(os.environ.get("REPS", "20"))
DEV = torch.device("neuron:0")
bf = torch.bfloat16
PEAK_BF16 = 128 * 128 * 512 * 2 / 224.5e-9 * LNC / 1e12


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


def rel(y, ref):
    y = y.float().cpu()
    return ((y - ref).norm() / ref.norm()).item()


def im2col(buf):
    """buf [C, T+2, H+2, W+2] -> [T*H*W, 27*C], column order (tap, c) with tap = (kt, kh, kw)."""
    C, Tp, Hp, Wp = buf.shape
    T, H, W = Tp - 2, Hp - 2, Wp - 2
    cols = [buf[:, kt:kt + T, kh:kh + H, kw:kw + W].reshape(C, -1)
            for kt in range(3) for kh in range(3) for kw in range(3)]
    return torch.cat(cols, 0).t().contiguous()


def run(C, T, H, W, CO):
    torch._dynamo.reset()
    g = torch.Generator().manual_seed(0)
    buf = torch.randn(1, C, T + 2, H + 2, W + 2, generator=g).to(bf)
    w = (torch.randn(CO, C, 3, 3, 3, generator=g) * 0.02).to(bf)
    ref = F.conv3d(buf.float(), w.float())[0].reshape(CO, -1).t()           # [P, CO]
    P, K = T * H * W, 27 * C
    row = dict(C=C, T=T, H=H, W=W, CO=CO, P=P, K=K, lnc=LNC)
    fl = 2 * P * K * CO

    bd, wd = buf.to(DEV), w.to(DEV)
    f = torch.compile(lambda b, ww: F.conv3d(b, ww), backend="neuron", fullgraph=True, dynamic=False)
    us, y = bench(f, bd, wd)
    row.update(conv_bf16_us=round(us, 1), conv_bf16_rel=round(rel(y[0].reshape(CO, -1).t(), ref), 5))

    try:
        from kernels.vae_head_conv import head_conv, head_conv_weights
        wt = head_conv_weights(wd)
        bias = torch.zeros(CO, 1, dtype=torch.float32, device=DEV)
        f = torch.compile(lambda b, ww, bb: head_conv(b, ww, bb), backend="neuron", fullgraph=True, dynamic=False)
        us, y = bench(f, bd[0], wt, bias)
        y = y[0] if isinstance(y, tuple) else y
        row.update(nki_bf16_us=round(us, 1), nki_bf16_rel=round(rel(y.reshape(CO, -1).t(), ref), 5))
    except Exception as e:  # noqa: BLE001
        row.update(nki_bf16_err=f"{type(e).__name__}: {str(e)[:200]}")

    f = torch.compile(lambda b: im2col(b), backend="neuron", fullgraph=True, dynamic=False)
    us, X = bench(f, bd[0])
    row.update(im2col_us=round(us, 1))
    wm = wd.permute(0, 2, 3, 4, 1).reshape(CO, K)                         # [CO, (tap, c)] matches im2col
    f = torch.compile(lambda x, ww: x @ ww.t(), backend="neuron", fullgraph=True, dynamic=False)
    us, y = bench(f, X, wm)
    row.update(gemm_bf16_us=round(us, 1), gemm_bf16_rel=round(rel(y, ref), 5),
               gemm_bf16_pct_peak=round(100 * fl / us / 1e6 / PEAK_BF16, 1))

    kp = -(-K // ffn_mx.K_ALIGN) * ffn_mx.K_ALIGN
    np_ = -(-CO // 128) * 128
    Xp = F.pad(X, (0, kp - K)).contiguous()
    wp = F.pad(F.pad(wm, (0, kp - K)), (0, 0, 0, np_ - CO)).contiguous()
    if os.environ.get("CONV_ORIENT", "x") == "x":
        wq = ffn_mx.prequantize_weight(wp) if (np_ >= 512 or LNC == 1) else ffn_mx.prequantize_small(wp)
        f = torch.compile(lambda x, a, s: ffn_mx.mm(x, a, s), backend="neuron", fullgraph=True, dynamic=False)
        us, y = bench(f, Xp, *wq)
        y = y[:, :CO]
        row.update(orient="X @ Wq")
    else:
        # LNC2 quantize needs >= 512 rows (NCC_INKI016), the weight has CO < 512: run the transposed product
        # y^T [CO, P] = W [CO, K] @ X^T with W as the in-kernel-quantized lhs and X quantized by a separate
        # quantize call, timed on its own (it is a per-call cost) and added below.
        xq = ffn_mx.prequantize_weight(Xp)
        torch.neuron.synchronize()
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            for _ in range(REPS):
                xq = ffn_mx.prequantize_weight(Xp)
            torch.neuron.synchronize()
            ts.append((time.perf_counter() - t0) / REPS * 1e6)
        row.update(orient="W @ Xq^T", x_quant_us=round(min(ts), 1))
        f = torch.compile(lambda w_, a, s: ffn_mx.mm(w_, a, s), backend="neuron", fullgraph=True, dynamic=False)
        us, y = bench(f, wp, *xq)
        y = y[:CO].t()
        us += row["x_quant_us"]
    row.update(Kpad=kp, COpad=np_, gemm_mx_us=round(us, 1), gemm_mx_rel=round(rel(y, ref), 5),
               gemm_mx_pct_bf16_peak=round(100 * fl / us / 1e6 / PEAK_BF16, 1),
               gemm_mx_pct_mx_peak=round(25 * fl / us / 1e6 / PEAK_BF16, 1))
    best_bf = min(v for k, v in row.items() if k in ("conv_bf16_us", "nki_bf16_us"))
    row.update(mx_vs_best_bf16=round(best_bf / row["gemm_mx_us"], 3),
               mx_plus_im2col_vs_best_bf16=round(best_bf / (row["gemm_mx_us"] + row["im2col_us"]), 3))
    print("[conv] " + json.dumps(row), flush=True)
    if os.environ.get("OUT"):
        with open(os.environ["OUT"], "a") as fo:
            fo.write(json.dumps(row) + "\n")


def main():
    spec = os.environ.get("SHAPES", "96,4,120,192,96;192,4,60,96,192")
    for s in spec.split(";"):
        C, T, H, W, CO = (int(v) for v in s.split(","))
        try:
            run(C, T, H, W, CO)
        except Exception as e:  # noqa: BLE001
            print(f"[conv] {s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
