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

- 8 chips bf16, first try: out of device memory at NEFF load (DMA rings for spill reload, 158 MB). trn2 has 96 GB per
  device, 24 GB per LNC2 rank. Retried with the runtime OOM log.
