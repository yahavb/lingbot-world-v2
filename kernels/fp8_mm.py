"""Scaled FP8 Linear for trn2 (NeuronCore-v3, no MXFP8): y = (xq @ wq) * sx[m] * sw[n], e4m3 (max 240).

trn2's FP8 mode is nc_matmul(perf_mode=double_row): 256 contraction rows per instruction (the 128-partition SBUF
holds the two halves of each 256 block in a free dim of size 2), the same time as one bf16 128-row instruction, so
2x bf16 per instruction (docs/perf/MXFP8_TRN2.md). Scales: activation per row (computed in the graph every call),
weight per output column (once). trn2 has no float8_e4m3fn: run with UNSAFE_FP8FNCAST=1 and
NEURON_CC_FLAGS+=" --experimental-unsafe-fp8e4m3fn-as-fp8e4m3"; values are clamped to +-240, so the e4m3fn bits
are the e4m3 bits.

Kernel layout (v1): LNC2 grid of 2 programs, each owns half of N. Its weight half [K, N/2] is loaded into SBUF once
(<= ~80 KB per partition at the LingBot / LTX-2 shapes) with its column scales; then per 128-row M tile the
activation tile [K, 128] is loaded, the n tiles (<= 512 columns) accumulate K/256 double_row matmuls in PSUM, the
epilogue applies sx (per partition) and sw (per column) and writes bf16.
"""
import os

import torch
import nki
import nki.isa as nisa
import nki.language as nl
from torch_neuronx.nki_hop import wrap_nki

FP8_MAX = 240.0
K_ALIGN = 256
M_ALIGN = 128
LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))
# v3 knobs of the in-kernel-quantize kernel (each measured on its own, docs/perf/MXFP8_TRN2.md):
V3_AMAX = os.environ.get("FP8_V3_AMAX", "0") == "1"        # amax in one Vector abs_max reduce (no Scalar abs pass)
V3_QSCALAR = os.environ.get("FP8_V3_QSCALAR", "0") == "1"  # quantize multiply on Scalar instead of Vector
V3_EPI = os.environ.get("FP8_V3_EPI", "0") == "1"          # epilogue row scale on Scalar
V3_GROUP = int(os.environ.get("FP8_V3_GROUP", "1"))         # n tiles per stationary load (<= 4 PSUM banks)


@nki.jit
def _fp8_mm_kernel(xT, w, sx, swb):
    # xT [K, M] fp8, w [K, N] fp8, sx [M, 1] fp32, swb [128, N] fp32 (sw broadcast to 128 rows) -> out [M, N] bf16
    K, M = xT.shape
    _, N = w.shape
    KT2 = K // 256
    NP = nl.num_programs(axes=0)
    NH = N // NP
    pid = nl.program_id(axis=0)
    out = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    w_sb = nl.ndarray((128, KT2, 2, NH), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w.ap(pattern=[[N, 128], [256 * N, KT2], [128 * N, 2], [1, NH]], offset=pid * NH))
    sw_sb = nl.ndarray((128, NH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sw_sb, src=swb.ap(pattern=[[N, 128], [1, NH]], offset=pid * NH))

    ntiles = []
    n0 = 0
    while n0 < NH:
        ntiles.append((n0, min(512, NH - n0)))
        n0 += 512

    for mt in nl.affine_range(M // 128):
        x_sb = nl.ndarray((128, KT2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=xT.ap(pattern=[[M, 128], [256 * M, KT2], [128 * M, 2], [1, 128]], offset=mt * 128))
        sx_sb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sx_sb, src=sx.ap(pattern=[[1, 128], [1, 1]], offset=mt * 128))
        o_sb = nl.ndarray((128, NH), dtype=nl.bfloat16, buffer=nl.sbuf)
        G = V3_GROUP if V3_GROUP > 0 else 1
        for g0 in range(0, len(ntiles), G):   # V3_GROUP n tiles share each stationary load (one PSUM bank each)
            grp = ntiles[g0:g0 + G]
            pss = [nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.psum) for (_, cw) in grp]
            for t in range(KT2):
                for ps, (c0, cw) in zip(pss, grp):
                    nisa.nc_matmul(ps[0:128, 0:cw], x_sb[0:128, t, 0:2, 0:128], w_sb[0:128, t, 0:2, c0:c0 + cw],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(t > 0))
            for ps, (c0, cw) in zip(pss, grp):
                tmp = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.sbuf)
                if V3_EPI:   # row scale on Scalar, column scale on Vector
                    nisa.activation(dst=tmp, op=nl.copy, data=ps, scale=sx_sb)
                else:
                    nisa.tensor_scalar(dst=tmp, data=ps, op0=nl.multiply, operand0=sx_sb)
                nisa.tensor_tensor(dst=o_sb[0:128, c0:c0 + cw], data1=tmp, data2=sw_sb[0:128, c0:c0 + cw],
                                   op=nl.multiply)
        nisa.dma_copy(dst=out.ap(pattern=[[N, 128], [1, NH]], offset=mt * 128 * N + pid * NH), src=o_sb)
    return out


_mm = wrap_nki(_fp8_mm_kernel)


# v2: the activation quantize moves into the kernel (v1 paid ~233 us of XLA quantize + transpose at 1088 x 5120).
# Per 128-row M tile: load x [128, K] bf16 rows (contiguous), |x| on Scalar, row max on Vector,
# scale and cast to fp8 on Vector, then K/128 tensor-engine transposes (bf16, bit exact on v3;
# an fp8 PSUM output is refused) into the double_row layout, the PSUM -> SBUF copies (alternating Vector / Scalar)
# round to fp8. sx stays in SBUF for the epilogue.
@nki.jit
def _fp8_mm2_kernel(x, w, swb):
    # x [M, K] bf16 (any M, K % 256 == 0), w [K, N] fp8, swb [128, N] fp32 -> out [M, N] bf16
    M, K = x.shape
    _, N = w.shape
    KT2 = K // 256
    NP = nl.num_programs(axes=0)
    NH = N // NP
    pid = nl.program_id(axis=0)
    out = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    w_sb = nl.ndarray((128, KT2, 2, NH), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_sb, src=w.ap(pattern=[[N, 128], [256 * N, KT2], [128 * N, 2], [1, NH]], offset=pid * NH))
    sw_sb = nl.ndarray((128, NH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=sw_sb, src=swb.ap(pattern=[[N, 128], [1, NH]], offset=pid * NH))

    ntiles = []
    n0 = 0
    while n0 < NH:
        ntiles.append((n0, min(512, NH - n0)))
        n0 += 512

    def _tile(m0, mr):   # one M tile of mr <= 128 rows starting at row m0 (m0 may be symbolic)
        xb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=xb[0:mr, 0:K], src=x.ap(pattern=[[K, mr], [1, K]], offset=m0 * K))
        amax = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        if V3_AMAX:   # one Vector pass, max |x|
            nisa.tensor_reduce(dst=amax[0:mr], op=nl.abs_max, data=xb[0:mr], axis=1)
        else:
            junk = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=junk[0:mr], op=nl.abs, data=xb[0:mr])          # Scalar (its reduce only sums)
            nisa.tensor_reduce(dst=amax[0:mr], op=nl.maximum, data=junk[0:mr], axis=1)   # Vector
        sx_sb = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sx_sb[0:mr], data=amax[0:mr], op0=nl.maximum, operand0=1e-12, op1=nl.multiply,
                           operand1=1.0 / FP8_MAX)
        inv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv[0:mr], data=sx_sb[0:mr])
        xq = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)   # scaled, rounded to fp8 in the PSUM copy
        if V3_QSCALAR:   # the scale multiply on Scalar
            nisa.activation(dst=xq[0:mr], op=nl.copy, data=xb[0:mr], scale=inv[0:mr])
        else:
            nisa.tensor_scalar(dst=xq[0:mr], data=xb[0:mr], op0=nl.multiply, operand0=inv[0:mr])
        x_sb = nl.ndarray((128, KT2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        for t in range(KT2):
            for j in range(2):
                kk = 256 * t + 128 * j
                pt = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)   # fp8 PSUM out: checkMatmultOutputs
                nisa.nc_transpose(dst=pt[0:128, 0:mr], data=xq[0:mr, kk:kk + 128], engine=nisa.engine.tensor)
                if (2 * t + j) % 2 == 0:
                    nisa.tensor_copy(dst=x_sb[0:128, t, j, 0:mr], src=pt[0:128, 0:mr], engine=nisa.engine.vector)
                else:
                    nisa.activation(dst=x_sb[0:128, t, j, 0:mr], op=nl.copy, data=pt[0:128, 0:mr])
        o_sb = nl.ndarray((128, NH), dtype=nl.bfloat16, buffer=nl.sbuf)
        G = V3_GROUP if V3_GROUP > 0 else 1
        for g0 in range(0, len(ntiles), G):   # V3_GROUP n tiles share each stationary load (one PSUM bank each)
            grp = ntiles[g0:g0 + G]
            pss = [nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.psum) for (_, cw) in grp]
            for t in range(KT2):
                for ps, (c0, cw) in zip(pss, grp):
                    nisa.nc_matmul(ps[0:mr, 0:cw], x_sb[0:128, t, 0:2, 0:mr], w_sb[0:128, t, 0:2, c0:c0 + cw],
                                   perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(t > 0))
            for ps, (c0, cw) in zip(pss, grp):
                tmp = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.sbuf)
                if V3_EPI:   # row scale on Scalar, column scale on Vector
                    nisa.activation(dst=tmp[0:mr], op=nl.copy, data=ps[0:mr], scale=sx_sb[0:mr])
                else:
                    nisa.tensor_scalar(dst=tmp[0:mr], data=ps[0:mr], op0=nl.multiply, operand0=sx_sb[0:mr])
                nisa.tensor_tensor(dst=o_sb[0:mr, c0:c0 + cw], data1=tmp[0:mr], data2=sw_sb[0:mr, c0:c0 + cw],
                                   op=nl.multiply)
        nisa.dma_copy(dst=out.ap(pattern=[[N, mr], [1, NH]], offset=m0 * N + pid * NH), src=o_sb[0:mr, 0:NH])

    MT = M // 128
    for mt in nl.affine_range(MT):
        _tile(mt * 128, 128)
    if M % 128:   # partial last tile (e.g. M = 1088 = 8.5 x 128): no pad / slice in the graph
        _tile(MT * 128, M % 128)
    return out


_mm2 = wrap_nki(_fp8_mm2_kernel)


# v4: split M between the two LNC2 programs (v2 split N, so both cores quantized ALL of x: ~half the v2 time at
# 1088 x 5120). Program p owns M tiles 2i + p: phase A quantizes them once into SBUF (x^T fp8 in the double_row
# layout + row scales), phase B streams the weight in <= 512-column chunks and runs every owned tile against each
# chunk. An odd last tile (or a partial one) is done by both programs, each on its own half of N (v2's split), so
# nothing branches on the program id. Owned tiles per group: GROUP_ROWS rows (SBUF ~K bytes per tile per partition).
V4_GROUP_TILES = int(os.environ.get("FP8_V4_GROUP_TILES", "8"))


def _quant_tile(x, K, KT2, m0, mr, x_dst, sx_dst):
    """x rows [m0, m0 + mr) -> x_dst [128, KT2, 2, mr] fp8 (K on partitions), sx_dst [mr, 1] fp32 row scales."""
    xb = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=xb[0:mr, 0:K], src=x.ap(pattern=[[K, mr], [1, K]], offset=m0 * K))
    junk = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.activation(dst=junk[0:mr], op=nl.abs, data=xb[0:mr])
    amax = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=amax[0:mr], op=nl.maximum, data=junk[0:mr], axis=1)
    nisa.tensor_scalar(dst=sx_dst[0:mr], data=amax[0:mr], op0=nl.maximum, operand0=1e-12, op1=nl.multiply,
                       operand1=1.0 / FP8_MAX)
    inv = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv[0:mr], data=sx_dst[0:mr])
    xq = nl.ndarray((128, K), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xq[0:mr], data=xb[0:mr], op0=nl.multiply, operand0=inv[0:mr])
    for t in range(KT2):
        for j in range(2):
            kk = 256 * t + 128 * j
            pt = nl.ndarray((128, 128), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=pt[0:128, 0:mr], data=xq[0:mr, kk:kk + 128], engine=nisa.engine.tensor)
            if j == 0:
                nisa.tensor_copy(dst=x_dst[0:128, t, j, 0:mr], src=pt[0:128, 0:mr], engine=nisa.engine.vector)
            else:
                nisa.activation(dst=x_dst[0:128, t, j, 0:mr], op=nl.copy, data=pt[0:128, 0:mr])


def _mm_tile(KT2, x_t, sx_t, mr, w_chunk, sw_chunk, cw, o_dst):
    """o_dst[0:mr, 0:cw] (bf16) = (x_t^T @ w_chunk) * sx_t * sw_chunk, K/256 double_row matmuls in one PSUM bank."""
    ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
    for t in range(KT2):
        nisa.nc_matmul(ps[0:mr, 0:cw], x_t[0:128, t, 0:2, 0:mr], w_chunk[0:128, t, 0:2, 0:cw],
                       perf_mode=nisa.matmul_perf_mode.double_row, accumulate=(t > 0))
    tmp = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=tmp[0:mr, 0:cw], op=nl.copy, data=ps[0:mr, 0:cw], scale=sx_t[0:mr])
    nisa.tensor_tensor(dst=o_dst[0:mr, 0:cw], data1=tmp[0:mr, 0:cw], data2=sw_chunk[0:mr, 0:cw], op=nl.multiply)


@nki.jit
def _fp8_mm4_kernel(x, w, swb):
    # x [M, K] bf16 (any M, K % 256 == 0), w [K, N] fp8, swb [128, N] fp32 -> out [M, N] bf16
    M, K = x.shape
    _, N = w.shape
    KT2 = K // 256
    NP = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    out = nl.ndarray((M, N), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    T_FULL = M // 128
    PAIRS = T_FULL // NP                  # owned full tiles per program: tile index NP * i + pid
    REST = M - PAIRS * NP * 128           # rows left (< NP * 128): both programs, N split

    def nchunks(n_lo, n_len):
        cs, c = [], 0
        while c < n_len:
            cs.append((n_lo + c, min(512, n_len - c)))
            c += 512
        return cs

    G = max(1, V4_GROUP_TILES)
    for g0 in range(0, PAIRS, G):
        gn = min(G, PAIRS - g0)
        xg = nl.ndarray((128, G, KT2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        sg = nl.ndarray((128, G), dtype=nl.float32, buffer=nl.sbuf)
        for i in range(gn):          # phase A: quantize this program's tiles of the group once
            _quant_tile(x, K, KT2, (NP * (g0 + i) + pid) * 128, 128, xg[0:128, i], sg[0:128, i:i + 1])
        for (c0, cw) in nchunks(0, N):   # phase B: stream the weight, every owned tile per chunk
            wc = nl.ndarray((128, KT2, 2, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.dma_copy(dst=wc[0:128, 0:KT2, 0:2, 0:cw],
                          src=w.ap(pattern=[[N, 128], [256 * N, KT2], [128 * N, 2], [1, cw]], offset=c0))
            swc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=swc[0:128, 0:cw], src=swb.ap(pattern=[[N, 128], [1, cw]], offset=c0))
            for i in range(gn):
                o = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
                _mm_tile(KT2, xg[0:128, i], sg[0:128, i:i + 1], 128, wc, swc, cw, o)
                nisa.dma_copy(dst=out.ap(pattern=[[N, 128], [1, cw]], offset=(NP * (g0 + i) + pid) * 128 * N + c0),
                              src=o[0:128, 0:cw])
    # the rest (< NP full tiles' rows): every program quantizes it and computes its own half of N (v2 split)
    NH = N // NP
    r0 = PAIRS * NP * 128
    while r0 < M:
        mr = min(128, M - r0)
        xr = nl.ndarray((128, KT2, 2, 128), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        sr = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        _quant_tile(x, K, KT2, r0, mr, xr, sr)
        for (c0, cw) in nchunks(0, NH):
            wc = nl.ndarray((128, KT2, 2, 512), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            nisa.dma_copy(dst=wc[0:128, 0:KT2, 0:2, 0:cw],
                          src=w.ap(pattern=[[N, 128], [256 * N, KT2], [128 * N, 2], [1, cw]], offset=pid * NH + c0))
            swc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=swc[0:128, 0:cw], src=swb.ap(pattern=[[N, 128], [1, cw]], offset=pid * NH + c0))
            o = nl.ndarray((128, 512), dtype=nl.bfloat16, buffer=nl.sbuf)
            _mm_tile(KT2, xr, sr, mr, wc, swc, cw, o)
            nisa.dma_copy(dst=out.ap(pattern=[[N, mr], [1, cw]], offset=r0 * N + pid * NH + c0), src=o[0:mr, 0:cw])
        r0 += 128
    return out


_mm4 = wrap_nki(_fp8_mm4_kernel)


def mm4(x, wq, swb):
    """v4: M split between the LNC2 programs, each quantizes only its rows (see _fp8_mm4_kernel)."""
    return _mm4[LNC](_pad_to(x, 1, K_ALIGN), wq, swb)


def mm2(x, wq, swb):
    """v2: x [M, K] bf16 -> [M, N] bf16, quantize inside the kernel (K padded to 256 by the caller's weight)."""
    return _mm2[LNC](_pad_to(x, 1, K_ALIGN), wq, swb)   # any M (partial last tile in the kernel)


def _pad_to(t, dim, align):
    n = t.shape[dim]
    p = -(-n // align) * align - n
    if p == 0:
        return t
    pad = [0, 0] * (t.dim() - 1 - dim) + [0, p]
    return torch.nn.functional.pad(t, pad)


def prequantize_weight(w):
    """w [N, K] bf16 -> (wq [Kp, N] fp8 (as torch e4m3fn), swb [128, N] fp32 column scales broadcast)."""
    sw = w.float().abs().amax(dim=1).clamp(min=1e-12) / FP8_MAX           # [N]
    wq = (w.float() / sw[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    wq = _pad_to(wq.t().contiguous(), 0, K_ALIGN)                          # [Kp, N]
    return wq, sw[None, :].expand(128, -1).contiguous()


def quantize_act(x):
    """x [M, K] -> (xT [Kp, Mp] fp8, sx [Mp, 1] fp32); per-row scale, in the graph every call."""
    sx = x.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_MAX
    xq = (x.float() / sx).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    xT = _pad_to(_pad_to(xq, 0, M_ALIGN).t().contiguous(), 0, K_ALIGN)    # [Kp, Mp]
    return xT, _pad_to(sx, 0, M_ALIGN)


def mm_q(xT, sx, wq, swb):
    return _mm[LNC](xT, wq, sx, swb)


def mm(x, wq, swb):
    """x [M, K] bf16 -> [M, N] bf16 through the scaled FP8 kernel."""
    M = x.shape[0]
    xT, sx = quantize_act(x)
    return mm_q(xT, sx, wq, swb)[:M]
