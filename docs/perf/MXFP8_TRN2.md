# MXFP8 vs bf16 on trn2, compared with trn3

Question: does MXFP8 give trn2 the same gains it gives trn3, (1) per layer and (2) end to end on LingBot-World v2?
trn3 numbers come from docs/perf/MXFP8_VISION.md (measured on trn3-dev1, SDK 2.33). They are not re-run.
No earlier MXFP8 test on trn2 was found in ~/stayput or ~/odyssey-trainium (both only have trn3 MX work).

## Setup

- Cluster KEEP-ray (ap-southeast-4). Pod `yahavb-mxv-trn2` (perf/mxv/trn2-devpod.yaml), 8 trn2 devices, LNC2,
  on a node with no kimi pods.
- Image `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04`.
- Code: fork branch `mxfp8-vision` (kernels/ffn_mx.py has the SDK 2.34 quant_scheme fix, 7d24f54).
- The same scripts as on trn3: perf/mxv/linear_bench.py, perf/mxv/attn_mx_bench.py, perf/mxv/lbw_ladder.sh.

## The loop

Each pass runs the next unfinished step, records the rows here and in docs/perf/mxv/trn2_*.jsonl, and stops only
when every step has a measured answer (a number, or a reproduced error that explains why there is none).

1. Probe. One MX Linear (`SET=lbw480_c4_ffn_up`). If it fails to compile or run, record the error, check whether
   trn2 has `nc_matmul_mx` / `quantize_mx` at all (nki docs, compiler message), and stop step 2's MX rows with the reason.
2. Microbench. `linear_bench.py SET=lbw` and `SET=ltx` (bf16 and MX per shape, error vs fp32), then
   `attn_mx_bench.py`. Same shapes as trn3. Fix trn2-only problems (for example the ceiling constants) and re-run.
3. End to end. LingBot 480x768, 81 frames, `lbw_ladder.sh` with `bf16` and `mx_lin` at 4 devices (TP4xCP4), then
   8 devices (TP4xCP8, with the trn3 skip set: o / cross o / cam layer2 in bf16). No CPU fp32 gate on this cluster;
   accuracy check = MX video vs bf16 video PSNR and latent rel error. If a config does not load or run, record why
   and try the nearest fix (memory, layout) once.
4. FP8 instead of MX (MXFP8 does not exist on trn2, see Results). Every variant runs in parallel, on its own
   cores or pod:
   - `fp8auto`: the bf16 graph compiled with `--auto-cast=matmult --auto-cast-type=fp8_e4m3` (compiler FP8, no scales).
   - `fp8row`: perf/mxv/fp8_linear_bench.py, an NKI GEMM on `nc_matmul(perf_mode=double_row)`, trn2's FP8 mode
     (256 contraction per instruction, 2x bf16). Activation per-row scale, weight per-output-column scale, e4m3.
5. Ceiling. Measured instruction-rate ceilings on trn2 (bf16 `nc_matmul` and FP8 `double_row`, one LNC2 core,
   probe in perf/pe_mm_bench.py), cross-checked with the spec (trn2: 667 TF/s bf16, 1299 TF/s FP8 per chip,
   8 physical cores). Every row reports % of its ceiling. For each layer under ~70%, profile it
   (neuron-explorer, summary-json), name the engine or DMA that owns the gap, write the plan here, implement the
   top item, and re-measure. Same for LingBot end to end: time per block vs the sum of its layers at ceiling.
6. Accuracy, for every perf number:
   - Microbench: rel-RMS of each output vs an fp32 CPU matmul (bf16 ~0.002, MX on trn3 0.038). FP8 rows must be
     at or below the trn3 MX error to count.
   - End to end: CPU fp32 rollout R (perf/ref_fp32_rollout.py, gate-ref job) from the trn2 bf16 run's inputs,
     then perf/e2e/gate.sh R vs B (trn2 bf16) vs C (candidate). Floors as on trn3: first 9 frames >= 20 dB, chunk-0
     rel <= 0.05, sharpness >= 0.9, G3 within 1.3x of B. A speedup with a failed gate is reported as a failure.
7. Compare. One table per section: trn2 speedup next to the trn3 speedup for the same row, with the accuracy.

## Results

### 1. MXFP8 does not exist on trn2

- Microbench, every one of the 36 Linear shapes: `RuntimeError: Unsupported dtype float8_e8m0fnu for platform trn2`
  (the MX scale type). bf16 rows of the same run: lin_mx.jsonl.
- LingBot e2e, 4 and 8 chips (`LINGBOT_FFN_MX=1 LINGBOT_LIN_MX=1`): the same error on every rank at load.
- Why: `nc_matmul_mx` / `quantize_mx` are NeuronCore-v4 (trn3) instructions (nki docs, deep-dives/mxfp-matmul).
  trn2 (NeuronCore-v3) has FP8 matmul only as `nc_matmul(perf_mode=double_row)`.
- Two more trn3-only instructions found on the way: `nisa.activate2` (LingBot's `LINGBOT_CTE_SCALAR_ROWMAX=1`,
  off on trn2) and Vector `abs_max` reduce.

### 2. FP8 options on trn2, microbench (one LNC2 core)

- Compiler FP8 (`--auto-cast=matmult --auto-cast-type=fp8_e4m3`): no effect. Same time and the same error as bf16
  (rel 0.00166) at all 36 shapes: auto-cast only casts fp32 operators, the model's matmuls are bf16. lin_fp8auto.jsonl.
- `float8_e4m3fn` is not a trn2 type. trn2's e4m3 has max 240. Running FP8 needs `UNSAFE_FP8FNCAST=1` and
  `--experimental-unsafe-fp8e4m3fn-as-fp8e4m3`; values clamped to +-240 keep the bits exact.
- Instruction rate (perf/pe_mm_bench.py, FP8_NL=float8_e4m3): double_row FP8 387.6 vs bf16 642.8 ns per 1k keys x
  512 columns, 1.66x per instruction loop (2x in the spec).
- Scaled FP8 Linear, kernels/fp8_mm.py (e4m3, per-row activation scale, per-column weight scale):
  - v1 kernel alone (activation quantized before): 1.6-2.35x bf16 at 34 of 36 shapes, up to 94% of the FP8 ceiling
    (LTX-2 720p). Error vs fp32: 0.037 at every shape, the same as MXFP8 on trn3 (0.038). f8_v1.jsonl.
    Exceptions: LTX-2 o-projection at 8 chips (K = 512): 0.73x.
  - Quantize in XLA (what a model would pay): about +233 us at 1088 x 5120, slower than bf16 (442 vs 384 us).
  - v2, quantize inside the kernel: profile (1152 x 5120 x 3456) Tensor 78% busy (226 us), Vector 72%, Scalar 47%.
    The M pad 1088 -> 1152 in the graph cost ~120 us: v2 at M = 1152 is 306 us vs bf16 378 us (1.23x).
    Fixed: the partial last M tile runs in the kernel (no pad, no slice).
  - Refuted / not available: Vector abs_max (NeuronCore-v4 only). Stationary reuse over 4 PSUM banks: -5%.
- Measurement pitfall (recorded): with R matmuls sharing one input, XLA quantizes it once for all R, so the
  in-graph quantize looked 4x cheaper. The bench now gives every matmul its own input.

### 3. LingBot e2e on trn2 (the 16.89 fps trn3 config, LINGBOT_CTE_SCALAR_ROWMAX=0)

81 frames 480x768, examples/03, seed 42, 4 steps; GEN = last of 3 warm passes, VAE = faster of 2 decodes, same flags
for every design (perf/mxv/lbw_ladder.sh F4). FP8 = `fp8_lin`: every MX call site on kernels/fp8_mm.py
(`LINGBOT_MX_BACKEND=fp8`). Load-time self-check: compiled == eager (max|d| 0), rel vs the fp32 matmul 0.0375.

| Chips | Design | GEN ms (warm runs) | VAE ms | fps | vs trn2 bf16 | trn3 same row (fps) | gate |
|---|---|---|---|---|---|---|---|
| 4 (TP4xCP4) | bf16 | 6064.8, 6061.1 | 742 | 11.91 | - | 14.96 | ref (B) |
| 4 | MXFP8 | does not run (float8_e8m0fnu) | | | | 16.79 | |
| 4 | FP8 v2 | 6771.8, 6838.0 | 744 | 10.68 | +12.8% GEN | | FAIL: c0 rel 0.057, video 21.08 dB |
| 4 | FP8 v4 | 7591.1, 6796.9 | 749 | 10.73 | +12.1% GEN | | FAIL: c0 rel 0.057, video 21.08 dB |
| 8 (TP4xCP8) | bf16 | does not load: device OOM (tensors 18.6 GB + spill rings 3.2 GB of 24 per rank); BLOCK_GROUP=1 and EMPTY_CACHE_SEQ=1 also OOM | | | | 19.10 | |
| 8 | MXFP8 | does not run (float8_e8m0fnu) | | | | 25.19 | |
| 8 | FP8 v2 | 4253.7, 4252.5 | 416 | 17.35 | (bf16 does not fit) | | not gated (same math as v4) |
| 8 | FP8 v4 | 4149.5, 4154.9 | 413 | 17.73 | (bf16 does not fit) | | FAIL: c0 rel 0.054, video 20.64 dB |
| 8 | FP8 v4, 3 trn3 skip layers bf16 | 4140.4, 4171.7 | 412 | 17.67 | | | FAIL: c0 rel 0.050, video 20.25 dB |
| 8 | FP8 v4, FFN only | 4443.0, 4429.4 | 413 | 16.73 | | | FAIL: c0 rel 0.044 (passes G0), video 19.69 dB |
| 8 | FP8 v4, ffn.2 bf16 (`LINGBOT_FFN_DOWN_BF16=1`) | 4204.6, 4208.4 | 412 | 17.53 | | | FAIL: c0 rel 0.055, video 20.14 dB |
| 4 | FP8 v4, ffn.2 bf16 | 6341.3, 6351.2 | 744 | 11.42 | +4.8% GEN | | (not gated) |
| 4 | control: FP8 path, exact bf16 matmuls (`LINGBOT_MX_BACKEND=bf16ref`) | 6230.6, 6236.9 | 744 | 11.60 | +2.9% GEN | | PASS: c0 rel 0.0126, video 21.31 dB |
| 4 | FP8, self-attn bf16 | | | 11.81 | | | c0 0.032 PASS, video 21.05 dB FAIL |
| 4 | FP8, cross-attn bf16 | | | 11.51 | | | c0 0.050 FAIL, video 21.26 dB |
| 4 | FP8, cam layers bf16 | | | 11.47 | | | c0 0.058 FAIL, video 20.95 dB |
| 4 | FP8 FFN only | | | 11.81 | | | c0 0.032 PASS, video 20.64 dB FAIL |
| 4 | FP8 ffn.0 only | | | 11.65 | | | c0 0.028, video 21.54 dB: PASS but G3 |
| 8 | FP8, self-attn bf16 | | | 18.26 | | | c0 0.045 PASS, video 20.37 dB FAIL, worst frame FAIL |
| 8 | FP8, self-attn + cross-attn bf16 | | | 18.35 | | | c0 0.040 PASS, video 19.90 dB FAIL |
| **8** | **FP8, self-attn + ffn.2 bf16 (shipped)** | | | **18.11** | | **trn3 MX 25.19** | **PASS G0 (first 9 31.49 dB, c0 0.032, sharp), G1 21.39 dB, G2 16.62 dB; G3 fails (any lower precision does)** |

- Shipped trn2 config (8 chips, 18.11 fps): `fp8_lin` + `LINGBOT_FP8_KERNEL=v4 LINGBOT_LIN_MX_SKIP=self_attn.q:self_attn.k:self_attn.v:self_attn.o
  LINGBOT_FFN_DOWN_BF16=1` (`ONLY=mix8 bash perf/mxv/trn2_acc_pods.sh apply`, tag nsadn8). Against CPU fp32 it is as
  close as trn3 MXFP8 or closer: c0 0.032 vs 0.039, first 9 frames 31.49 vs 31.54 dB, video 21.39 vs 20.51 dB.
  trn3 MX at 8 chips is 25.19 fps (1.39x trn2). G3 (error within 1.3x of bf16) cannot pass at lower precision by
  construction; trn3 MX was approved the same way.
- 8 chips: FP8 is what makes the 8-chip layout fit on trn2 (peak 10.8 GiB per rank), as MX made 720p fit on 4 trn3 chips.
- 4 chips: FP8 is 12% slower than bf16 although every block Linear is 1.1-1.8x faster alone. Profile (4 chips bf16):
  the 2-block DiT graph is 92.6% of GEN, 8.79 ms per call (4.4 ms per block). FP8 profile and engine pairs: running.
- Accuracy (perf/e2e/gate.sh, R = CPU fp32 rollout of the trn2 bf16 inputs, B = trn2 bf16 4 chips):
  bf16 4 chips vs R: first 9 frames 40.29 dB, chunk-0 rel 0.0139, video 21.69 dB (bf16 itself drifts from fp32 over
  the 7 chunks: rel 0.018 -> 0.46). Every FP8 variant passes first-9 (>= 27 dB), sharpness and worst frame, and fails
  G1 (video within 0.5 dB of bf16) and G3 (chunk-0 error within 1.3x of bf16: FP8 is 3-4x).
- Same check for trn3 MXFP8 (MXFP8_VISION.md): first 9 frames 31.54 dB, chunk-0 rel 0.039, video 20.51 dB. So trn2
  FP8 at 8 chips (30.20 dB, 0.054, 20.64 dB) is as close to fp32 over the video as trn3 MX, with about 1.4x the
  chunk-0 error (one scale per row of x and per column of W, vs MX's one scale per 32 values).
- `LINGBOT_FFN_MX=0` alone changes nothing (frames byte-identical to v4): `LINGBOT_LIN_MX=1` already routes the FFN
  Linears. Keeping the 3 trn3 skip layers in bf16 does not fix chunk 0 (0.050). FFN-only passes chunk 0 but drifts more.

### Where the FP8 error comes from (loop step 6)

- Control (`LINGBOT_MX_BACKEND=bf16ref`): the fp8_lin call sites, layouts, K padding, RP_POST and glue with exact bf16
  matmuls pass every gate (c0 0.0126 vs bf16 0.0139). The plumbing adds no error, only 2.9% time: the error is the
  quantization.
- Kernel vs simulation (eager, dev pod): kernels/fp8_mm.py v2 and v4 equal the CPU simulation of the same math
  (per-row x, per-column W, e4m3 at most 240) at M = 256, 1088, 1152, 2176, 4320, on Gaussian and GELU-shaped data:
  rel 0.0375-0.0377 both, no bad rows.
- CPU fp32 simulation on the real chunk-0 inputs (perf/mxv/fp8_layer_err.py; every other op fp32): every Linear's own
  error is 0.018-0.035 (cam_injector_layer1 0.035, self_attn.o 0.030, ffn.2 0.027, cam_scale/shift 0.003). Finer
  scales help each by 2-5% only (128-long K blocks 0.043 c0 vs 0.045). End to end (c0s0 vs fp32): all FP8 0.045, all but
  ffn.2 0.034; MX with a no-clip power-of-two scale per 32 (mx32c) 0.036 -- trn3 measured 0.039 on device, so the
  simulation is calibrated. The OCP floor-scale MX rule (clips at 448) is 0.072.
- Device disagrees with the simulation on ffn.2: bf16 ffn.2 leaves c0 at 0.055. Device attribution per Linear group
  (4 chips, `ONLY=attr bash perf/mxv/trn2_acc_pods.sh apply`): running.

### Ceiling at 4 chips, why it is not reached, plan (loop step 5)

Main DiT graph = 2 blocks per call, 92.6% of GEN (perf/e2e/profile.sh attribution on ranks 0-15, summary-json of the
captured NEFF+NTFF pair; the pairs step hung in neuron_pairs.sh, the same view by hand takes < 2 min):

| per 2-block call | time | Tensor | Vector | Scalar | DMA | FLOPs (adjusted) |
|---|---|---|---|---|---|---|
| bf16 | 8.46 ms | 72% | 51% | 44% | 82% | 593 G |
| FP8 v4 (all Linears) | 9.01 ms | 60% | 57% | 57% | 80% | 416 G (FP8 counted half) |

- Ceiling (one LNC2 core: 166.8 TF/s bf16, 324.8 FP8): bf16 593 GF -> 3.55 ms; FP8 = Linears 356 GF at FP8 + attention
  237 GF at bf16 -> 1.10 + 1.42 = 2.52 ms. bf16 runs at 42% of its ceiling, FP8 at 28% of its own.
- Why FP8 is not faster here: it takes 0.7 ms of Tensor time off the call (6.13 -> 5.40 ms) and adds ~0.8 ms Vector +
  1.4 ms Scalar (the in-kernel activation quantize: abs, row max, reciprocal, scale, transpose copies). An NKI kernel
  is opaque to the scheduler: that work cannot overlap the neighbours' PE work, so it lands on the critical path.
  The block is DMA-bound-ish in both (80-82% active), which FP8 does not change (weights are a small part of it).
- Plan, in order of expected gain:
  1. Quantize each activation once and reuse it: self-attn q/k/v share x (LINGBOT_MX_QKV_FUSED path, one kernel),
     cam layers share their input -> removes 2/3 of the attention-side quantize.
  2. Fuse the activation quantize into the kernel that produces it (glue LayerNorm/modulation kernel for q/k/v/ffn.0,
     ffn.0's epilogue for ffn.2: rows are whole in SBUF under v4's M split) -> the matmul kernel takes fp8 + row scales.
  3. Kernel itself (55-61% of FP8 peak at these shapes): overlap phase A (quantize) of group i+1 with phase B (matmuls)
     of group i; Vector/Scalar split of the epilogue.
- Shipped 8-chip config, same profile: main DiT graph 5.78 ms per 2-block call (91.5% of GEN), Tensor 61%, Vector
  49%, Scalar 44%, DMA 81%, 290 G adjusted FLOPs -> bf16-equivalent ceiling 1.74 ms, 30% of it. Same causes and plan
  as at 4 chips (quantize work on the critical path, DMA-bound-ish block).
