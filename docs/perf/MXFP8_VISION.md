# MXFP8 vs bf16 on vision models (trn3-dev1): LingBot-World v2, LTX-2, Odyssey O3

Question: does MXFP8 (`nc_matmul_mx`, 4x the contraction per instruction of bf16) make compute-bound vision models
faster on trn3, per layer type (Linear, attention, convolution), or not and why. Method: the e2e-latency-optimization
skill (same build / flags / layout / chips for both designs, CPU fp32 gate, profile, record refutations).
Raw rows: `docs/perf/mxv/*.jsonl`; ledger: `docs/perf/perf_ledger.jsonl` (ids `mxv_*`).

Hardware / build: trn3-dev1.48xlarge node ip-192-168-192-137, pod `yahavb-mxv-lbw` (claim `xl-lnc2` = 8 devices,
LNC2), image `torch-neuronx:2.14.0-neuronx-py314-sdk2.33.0-ubuntu26.04` (neuronx-cc 2.28, nki 0.7).

## 1. Linear, one layer at a time (perf/mxv/linear_bench.py)

One LNC2 logical core. Each design timed inside one compiled graph (torch.compile, fullgraph), best of 3 x 20 reps.
bf16 = neuronx-cc's matmul; MX = `kernels/ffn_mx.mm` (nkilib `matmul_mxfp8`, weight quantized once, activation
quantized in the kernel every call, `LINGBOT_MX_FAST_DMA=1`, default tiles). Ceilings per LNC2 core derived from the
MXFP8_O3.md instruction probe: bf16 149.5 TF/s, MX 598 TF/s. Shapes are per rank: LingBot / O3 = Wan 14B block at TP4,
M = tokens of one 3-frame chunk / CP (pad 32); LTX-2 = video stream (dim 4096, ffn 16384) at TP4 / TP8, M = all
video tokens of a pass. Error: rel-RMS vs an fp32 CPU matmul, worst of the outputs: bf16 0.0017, MX 0.038 everywhere.

| Shape (model res chips: layer) | M | K x N | bf16 us (% ceil) | MX us (% ceil) | speedup |
|---|---|---|---|---|---|
| LingBot 480 4c: fused qkv | 1088 | 5120 x 3840 | 362.8 (79) | 159.5 (45) | 2.28 |
| LingBot 480 4c: o (K pad 1280 -> 1536) | 1088 | 1280 x 5120 | 121.2 (79) | 54.0 (44) | 2.25 |
| LingBot 480 4c: ffn up | 1088 | 5120 x 3456 | 333.6 (77) | 140.7 (46) | 2.37 |
| LingBot 480 4c: ffn down | 1088 | 3456 x 5120 | 324.5 (79) | 113.9 (57) | 2.85 |
| LingBot 480 8c: fused qkv | 544 | 5120 x 3840 | 223.1 (64) | 88.0 (41) | 2.54 |
| LingBot 480 8c: o | 544 | 1280 x 5120 | 84.4 (57) | 41.5 (29) | 2.03 |
| LingBot 480 8c: ffn up / down | 544 | | 204.5 / 198.9 (63 / 65) | 85.3 / 87.2 (38 / 37) | 2.40 / 2.28 |
| LingBot / O3 720 4c: fused qkv | 2720 | 5120 x 3840 | 816.4 (88) | 521.8 (34) | 1.57 |
| LingBot / O3 720 4c: q | 2720 | 5120 x 1280 | 284.1 (84) | 204.3 (29) | 1.39 |
| LingBot / O3 720 4c: o | 2720 | 1280 x 5120 | 274.4 (87) | 103.1 (58) | 2.66 |
| LingBot / O3 720 4c: ffn up | 2720 | 5120 x 3456 | 735.8 (88) | 660.1 (24) | **1.12** |
| LingBot / O3 720 4c: ffn down | 2720 | 3456 x 5120 | 720.2 (89) | 280.2 (58) | 2.57 |
| LingBot / O3 720 8c: fused qkv / ffn up / ffn down | 1376 | | 410.7 / 373.7 / 367.6 (87-89) | 163.2 / 170.0 / 137.0 (48-60) | 2.52 / 2.20 / 2.68 |
| LTX 480 4c: fused qkv | 5760 | 4096 x 3072 | 1086.4 (89) | 363.5 (67) | 2.99 |
| LTX 480 4c: ffn up / down | 5760 | 4096 x 4096 | 1468.2 (88) | 460.6 (70) | 3.19 |
| LTX 480 8c: fused qkv / ffn up / ffn down | 5760 | | 525.2 / 710.5 / 691.0 (91-94) | 198.2 / 225.4 / 232.3 (61-72) | 2.65 / 3.15 / 2.98 |
| LTX 720 4c: fused qkv | 14080 | 4096 x 3072 | 2625.9 (90) | 815.9 (73) | 3.22 |
| LTX 720 4c: o | 14080 | 1024 x 4096 | 830.8 (95) | 261.2 (76) | 3.18 |
| LTX 720 4c: ffn up / down | 14080 | 4096 x 4096 | 3368.4 / 3361.9 (94) | 1022.2 / 1020.5 (77) | **3.29** |
| LTX 720 8c: fused qkv / ffn up / ffn down | 14080 | | 1386.4 / 1736.0 / 1710.7 (86-92) | 469.1 / 542.7 / 542.0 (63-73) | 2.96 / 3.20 / 3.16 |

Findings:
1. **MX Linears beat bf16 on compute at every shape**, 2.0-3.3x. bf16 runs at 57-95% of its ceiling, so the gain is
   real compute, not a weak baseline. The gain grows with the matmul (LTX 720p: MX at 77% of the MX ceiling, 3.3x).
2. The K = 1280 o-projection pads to 1536 (+20% MX work) and still wins 2.0-2.7x: no Linear needs to stay bf16 for
   padding at these shapes (MXFP8_LNC1.md kept it bf16 at LNC1 for a 0.67 ms per-call pad cost; that was the pad op
   outside the kernel, not the padded matmul).
3. Weak spot: LingBot / O3 720p at 4 chips (M = 2720), K = 5120 layers with the default tiles: ffn up 1.12x (MX at
   24% of its ceiling), q 1.39x. The tuned tile tables cover M = 544 / 1088 / 2176 only; M = 2720 is untuned (next).
4. So the earlier "MX = bf16 end to end" (GEN 5.43 vs 5.42 s) is not explained by the Linears themselves: Linears are
   ~1/3 of the LingBot block, and the block's other work (attention ~1.5 ms of 3.6 ms, Scalar-exp bound; collectives;
   glue) does not change with MX. Section 2 measures it end to end.

Measurement pitfall (recorded): a graph with R = 4 independent bf16 matmuls returned wrong outputs (rel error 1.0 vs
fp32 for some of the 4) and an impossible time (355-376% of the bf16 ceiling) when the outputs were large (LTX
M x N >= 5760 x 3072); the same shape with one matmul per graph was correct at 89-94%. Every LTX row whose R = 4
bf16 output failed the check was re-timed with R = 1 (rows above). The bench now checks every output.

## 2. End to end, LingBot 480x768 (perf/mxv/lbw_ladder.sh)

Same pod, build and flags for both designs (F4 set in lbw_ladder.sh: fast DMA, CTE chain, V token-major, KV reuse,
...; the MX flags are no-ops for bf16). GEN = warm passes of kiro_mx4/e2e.sh, VAE = faster of 2 decodes. Gate =
perf/e2e/gate.sh vs the CPU fp32 rollout r480_ex03_s42. Pod yahavb-mxv-lbw, claim xl-lnc2.

| Chips (layout) | Config | GEN ms (warm runs) | VAE ms | fps | vs bf16 | gate |
|---|---|---|---|---|---|---|
| 4 (TP4xCP4) | bf16 | 4780.8; repeat 4766.6-4777.9 | 630-635 | 14.96 | - | PASS |
| 4 | MX FFN only | 4571.5 | 630 | 15.57 | -4.4% | PASS |
| 4 | MX all block Linears | 4194.1; repeat 4197.0-4205.4 | 630 | 16.79 | **-12.1%** | PASS |
| 4 | MX all, o / cross o / cam layer2 bf16 | 4259.7 | 630 | 16.57 | -10.9% | PASS |
| 8 (TP4xCP8) | bf16 | 3827.8 | 413 | 19.10 | - | PASS |
| 8 | MX FFN only | 5791.5 (anomaly, below) | 411 | 13.06 | +51% | PASS |
| 8 | MX all block Linears | 2842.4 | 412 | 24.89 | -25.7% | **FAIL** |
| 8 | MX all, o / cross o / cam layer2 bf16 | 2803.6; repeat 2804.8-2813.6 | 411 | 25.19 | **-26.8%** | PASS |

Findings:
1. MX wins end to end at both chip counts once all block Linears are MX: -12% GEN at 4 chips, -27% at 8 chips,
   both repeated within 0.3%. The VAE decode is unchanged (still bf16 convolutions; section 4).
2. Layers kept in bf16: at 8 chips the o-projection, the cross-attention o and the camera injector's layer 2 (all
   K = 1280 -> pad 1536, small M = 544). With them MX the gate fails; with them bf16 it passes. Keeping them bf16 is
   even 1.4% faster (2803.6 vs 2842.4 ms): at M = 544 their padding cost exceeds the MX gain. At 4 chips the skip set costs +1.5% and is not
   needed for the gate, so all-MX ships there.
3. Memory: peak allocated 11.75 GiB on rank 0 at 8 chips with MX.
4. 8-chip FFN-only anomaly: one graph (neff_1389dc4a, 14 executions) takes 98.6 ms instead of 23-30 ms; the
   all-Linear MX graphs do not show it. Recorded, not chased: the shipped config is all-Linear MX.

Profile (4 chips, MX all vs bf16, perf/e2e/profile.sh): the MX graph turns DMA-bound (81% DMA busy), Vector +13
points from the activation quantize; it captures 57% of the saving the per-layer bench predicts. MFU in the
profiler omits MX matmul FLOPs, so the Tensor busy share is the engine metric used.

## 3. LingBot 720p (SIZE=720*1280, runs the 704x1280 grid)

Both designs run with the one-section attention paths off (K_BLOCKED, CTE_CHAIN, V_TOKEN_MAJOR): 720p has 10560 keys
a chunk, above the 10240 flash threshold, so the kernel splits them into two sections and those paths assert. No gate:
the CPU fp32 reference exists only at 480.

| Chips | Design | GEN ms (warm passes) | VAE ms | fps | peak alloc GiB / rank |
|---|---|---|---|---|---|
| 8 | bf16 | 9510.1, 9497.3, 9497.6, 9494.6 | 930 | 7.77 | 22.9 |
| 8 | MX (o / cross o / cam layer2 bf16) | 8721.5, 8680.9, 8698.6, 8675.4 | 927 | 8.44 | |
| 4 | bf16 | **does not load**: out of device memory at NEFF load (DMA rings) | | | |
| 4 | MX all block Linears + M2720 tiles | 13770.7, 13758.4 | 1510 | 5.31 | 21.6 |

1. At 8 chips MX is 8.6% faster, smaller than at 480 (27%). Profiled (perf/e2e/profile.sh, r13prof_720*, main block
   graph, 640 executions per rank): the block takes 14.77 ms in bf16 (MFU 42.5%, Tensor busy 72.6%) and 13.68 ms in
   MX (Tensor busy 66.6%). Tensor-engine instruction time by source: the attention kernel (attention_cte_lb.py)
   32.3 ms in both designs, 57% of the bf16 Tensor work; the block Linears 15.4 ms in bf16 against 3.4 (MX kernel)
   + 3.0 (the bf16-kept o / cross o / cam layer2) in MX. MX cuts the Linears' Tensor work 2.4x, as the layer bench
   says, but at 720p the Linears are only 27% of it: attention grows with tokens squared and stays bf16 (section 4:
   P.V is bound by the exponentials on Scalar, 15.5 ms of Scalar instruction time in both designs; Q.K^T pads d 128 to
   512). Amdahl on the block window gives about 1.1 ms of 14.8, the measured gap.
2. At 4 chips MX is what makes 720p run at all: bf16 does not fit.

## 4. Attention (ladder steps 3 and 4), perf/mxv/attn_mx_bench.py

One LNC2 core, 10 heads (LingBot / O3 at TP4), d = 128, each product for all heads in one graph. MX P.V: V^T
quantized once (as an MX V cache would be), P quantized in the kernel each call. MX Q.K^T: K quantized once, Q padded
d 128 -> 512. Raw rows: docs/perf/mxv/attn_conv_r1.jsonl.

| Queries x keys | P.V bf16 / MX us | P.V speedup | Q.K^T bf16 / MX us | Q.K^T speedup |
|---|---|---|---|---|
| 1088 x 4352 (480, 4 chips, 1 chunk) | 347.5 / 261.9 | 1.33 | 270.3 / 265.9 | 1.02 |
| 1088 x 17408 (480, 4 chips, 4 chunks) | 1145.6 / 663.3 | 1.73 | 584.1 / 815.0 | 0.72 |
| 2656 x 10752 (720p, 4 chips) | 1226.7 / 1205.3 | 1.02 | 697.9 / 1049.9 | 0.66 |

1. Q.K^T stays bf16: its contraction is the head dim, 128. MX contracts 512 per instruction, so three quarters of
   every MX matmul is padding. That gives the same instruction count as bf16 plus a quantize: 0.66-1.02x. This holds
   for every model here (head dim 128).
2. P.V on its own wins up to 1.7x with long key windows. It stays bf16 in the model: the fused attention kernel is
   bound by the Scalar-engine exp, and the P.V matmul already runs under it. P is made in SBUF every call, so its
   quantize would land on the engines inside that bound loop. An in-kernel MX attention already lost
   (2.22 vs 1.27 ms, MXFP8_LNC1.md). Nothing new removes the exp bound, so it was not re-run.

## 5. VAE convolutions (ladder step 5), perf/mxv/conv_mx_bench.py

A causal 3x3x3 conv as the GEMM X[P, 27C] @ W[27C, CO] at the 16-rank 480 VAE tile, one LNC2 core. The MX GEMM
excludes building the tap-stacked operand (im2col), so it is the best case for any MX conv.

| Conv | bf16 conv3d us | MX GEMM us (best case) | speedup |
|---|---|---|---|
| stage 3, 96 -> 96, 92160 positions | 606.3 | 794.6 | 0.76 |
| stage 2, 192 -> 192, 23040 positions | 589.9 | 430.2 | 1.37 |

1. Stage 3 (96 channels) stays bf16: MX is slower even with the operand free. K pads 2592 -> 3072 and CO pads 96 -> 128.
2. Stage 2 (192 channels) could win up to 1.37x, but only if the 4-channel-interleaved operand is free. A real implicit
   MX conv builds it once per input tile; the taps are shifted views. One tap contracts 192, which fills 37.5% of an
   MX instruction. So the realistic ceiling is about 2x fewer matmul instructions than bf16, not 4.9x. Not built: the
   VAE decode is 411-630 ms of the pipeline and stage-2 convs are only part of it. The convs stay bf16.
3. LNC2 note: nkilib's quantize needs >= 512 rows when split over the two cores (NCC_INKI016). Small weights
   (CO < 512) use `ffn_mx.prequantize_small`, the one-split quantize launched on the LNC2 grid (same layout).
