"""Which block Linears carry the FP8 error, and which scale granularity fixes it (CPU fp32, real chunk-0 inputs).

    python3 perf/mxv/fp8_layer_err.py <c0s0_inputs.pt> <ckpt_dir> <upstream_repo> <ref_c0s0.pt|-> <out.json>

Runs the chunk-0 step-0 DiT forward of perf/ref_fp32_c0s0.py on CPU in fp32 with a hook on every block Linear that
trn2 runs in FP8 (model_fast _MX_LIN_NAMES + ffn.0 / ffn.2).

MODE=err (default): the forward stays fp32; each hooked Linear also computes its output under each simulated scheme
and accumulates ||sim - y||^2 and ||y||^2 per Linear name -> local rel-RMS per name and scheme.
MODE=sub: SUB="scheme:name,name;scheme:name" -- those Linears' outputs are REPLACED by the simulated scheme (the
rest stay fp32); prints the c0s0 rel-RMS against <ref_c0s0.pt> (the fp32 reference forward_c0s0.pt). SUB=all:<scheme>
replaces every hooked Linear.

Schemes (e4m3 values at most 240 = trn2's fp8_e4m3 range, exact in float8_e4m3fn):
  rowcol  x: one scale per row (amax/240), W: one per output column -- kernels/fp8_mm.py as shipped
  kb128   x: one scale per row per 128-long K block, W per column
  kb128w  x and W: one scale per 128-long K block (row of x / column of W)
  mx32    MXFP8: x and W one power-of-two scale per 32 along K, e4m3 max 448, OCP floor rule (clips above 448)
  mx32c   the same with the smallest power of two that does not clip (Gaussian: 0.038 = trn3 nc_matmul_mx measured)
"""
import inspect
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

inp_path, ckpt, upstream, ref_path, out_json = sys.argv[1:6]
MODE = os.environ.get("MODE", "err")
SCHEMES = os.environ.get("SCHEMES", "rowcol,kb128,kb128w,mx32").split(",")
LOCAL_ATTN_SIZE, SINK_SIZE = int(os.environ.get("LOCAL_ATTN_SIZE", "12")), int(os.environ.get("SINK_SIZE", "1"))
NAMES = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "cross_attn.q", "cross_attn.k", "cross_attn.v",
         "cross_attn.o", "cam_injector_layer1", "cam_injector_layer2", "cam_scale_layer", "cam_shift_layer",
         "ffn.0", "ffn.2")
F8 = torch.float8_e4m3fn


def _q(t, s, vmax):  # quantize-dequantize t / s to e4m3 (saturating at vmax)
    return (t / s).clamp(-vmax, vmax).to(F8).float() * s


def _blk(t, kb):  # [R, K] -> [R, K/kb, kb] (K zero-padded)
    k = t.shape[1]
    kp = -(-k // kb) * kb
    if kp != k:
        t = F.pad(t, (0, kp - k))
    return t.reshape(t.shape[0], kp // kb, kb), k


def qd(t, scheme, side):
    """quantize-dequantize a [R, K] operand (x rows, or W rows = output columns) along K"""
    t = t.float()
    if scheme == "rowcol" or (scheme == "kb128" and side == "w"):
        s = (t.abs().amax(1, keepdim=True) / 240).clamp_min(1e-30)
        return _q(t, s, 240)
    if scheme in ("kb128", "kb128w"):
        b, k = _blk(t, 128)
        s = (b.abs().amax(2, keepdim=True) / 240).clamp_min(1e-30)
        return _q(b, s, 240).reshape(t.shape[0], -1)[:, :k]
    if scheme == "mx32":
        b, k = _blk(t, 32)
        a = b.abs().amax(2, keepdim=True).clamp_min(1e-30)
        s = torch.exp2(torch.floor(torch.log2(a)) - 8)      # e8m0: amax / s in [256, 512) -> saturate to 448
        return _q(b, s, 448).reshape(t.shape[0], -1)[:, :k]
    if scheme == "mx32c":
        b, k = _blk(t, 32)
        a = b.abs().amax(2, keepdim=True).clamp_min(1e-30)
        s = torch.exp2(torch.ceil(torch.log2(a / 448)))     # smallest power of two with amax / s <= 448: no clip
        return _q(b, s, 448).reshape(t.shape[0], -1)[:, :k]
    raise ValueError(scheme)


def sim(lin, x, scheme):
    x2 = x.reshape(-1, x.shape[-1])
    y = qd(x2, scheme, "x") @ qd(lin.weight, scheme, "w").t()
    if lin.bias is not None:
        y = y + lin.bias.float()
    return y.reshape(*x.shape[:-1], -1)


def f32_attention(q, k, v, *args, **kwargs):
    o = F.scaled_dot_product_attention(q.transpose(1, 2).float(), k.transpose(1, 2).float(),
                                       v.transpose(1, 2).float())
    return o.transpose(1, 2).contiguous()


torch.set_num_threads(int(os.environ.get("THREADS", str(os.cpu_count()))))
torch.set_grad_enabled(False)
sys.path.insert(0, upstream)
torch.cuda.current_device = lambda: 0
import wan.modules.attention as A  # noqa: E402
A.attention, A.flash_attention = f32_attention, f32_attention
import wan.modules.model_fast as MF  # noqa: E402
MF.attention = MF.flash_attention = f32_attention

cfg = json.load(open(os.path.join(ckpt, "transformers", "config.json")))
kw = {k: v for k, v in cfg.items() if k in inspect.signature(MF.WanModelFast.__init__).parameters}
kw.update(local_attn_size=LOCAL_ATTN_SIZE, sink_size=SINK_SIZE)
t0 = time.time()
model = MF.WanModelFast(**kw).eval().float()
sd = torch.load(os.path.join(ckpt, "transformers-bf16.pth"), map_location="cpu", mmap=True)
sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
missing, _ = model.load_state_dict(sd, strict=False)
assert not missing, missing[:5]
del sd
print(f"[l8] loaded {time.time() - t0:.0f}s", flush=True)

sub = {}
if MODE == "sub":
    for part in os.environ["SUB"].split(";"):
        sch, names = part.split(":")
        for n in (NAMES if names == "all" else names.split(",")):
            sub[n] = sch
acc = {}


def hook_for(short):
    def hook(mod, args, out):
        x = args[0]
        if MODE == "sub":
            return sim(mod, x, sub[short]).to(out.dtype) if short in sub else None
        yr = out.float()
        den = yr.pow(2).sum().item()
        for sch in SCHEMES:
            d = acc.setdefault(short, {}).setdefault(sch, [0.0, 0.0])
            d[0] += (sim(mod, x, sch) - yr).pow(2).sum().item()
            d[1] += den
        return None
    return hook


nh = 0
for name, m in model.named_modules():
    if isinstance(m, nn.Linear) and name.startswith("blocks."):
        short = name.split(".", 2)[2]
        if short in NAMES:
            m.register_forward_hook(hook_for(short))
            nh += 1
print(f"[l8] hooked {nh} Linears, MODE={MODE} {sub if sub else SCHEMES}", flush=True)

inp = torch.load(inp_path, map_location="cpu")
x, t, ctx, y = inp["x"].float(), inp["t"].float(), inp["context"].float(), inp["y"].float()
seq_len, frame_seqlen = int(inp["seq_len"]), int(inp["frame_seqlen"])
n, d = model.num_heads, model.dim // model.num_heads
kv_cache = [{"k": torch.zeros(1, seq_len, n, d), "v": torch.zeros(1, seq_len, n, d),
             "global_end_index": torch.tensor([0], dtype=torch.long),
             "local_end_index": torch.tensor([0], dtype=torch.long)} for _ in model.blocks]
cross_cache = [{"k": torch.zeros(1, model.text_len, n, d), "v": torch.zeros(1, model.text_len, n, d),
                "is_init": torch.tensor([0], dtype=torch.long)} for _ in model.blocks]
t0 = time.time()
out = model(x=[x], t=t, context=[ctx], seq_len=seq_len, y=[y],
            dit_cond_dict={"c2ws_plucker_emb": [c.float() for c in inp["cam"]]},
            kv_cache=kv_cache, crossattn_cache=cross_cache, current_start=int(inp["current_start"]),
            max_attention_size=int(inp["max_attention_size"]), frame_seqlen=frame_seqlen)
out = (out[0] if isinstance(out, (list, tuple)) else out).float()
print(f"[l8] forward {time.time() - t0:.0f}s", flush=True)

res = {"mode": MODE}
if MODE == "err":
    res["local_rel"] = {k: {s: (v[0] / v[1]) ** 0.5 for s, v in d_.items()} for k, d_ in acc.items()}
    for k, d_ in res["local_rel"].items():
        print(f"[l8] {k:22s} " + "  ".join(f"{s} {v:.4f}" for s, v in d_.items()), flush=True)
else:
    res["sub"] = os.environ["SUB"]
    if ref_path != "-":
        ref = torch.load(ref_path, map_location="cpu").float().reshape(out.shape)
        res["c0s0_rel"] = ((out - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        print(f"[l8] SUB={res['sub']} c0s0 rel-RMS vs fp32 = {res['c0s0_rel']:.5f}", flush=True)
json.dump(res, open(out_json, "w"), indent=1)
