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
4. Compare. One table per section: trn2 speedup next to the trn3 speedup for the same row.

## Results

(filled in by the loop)
