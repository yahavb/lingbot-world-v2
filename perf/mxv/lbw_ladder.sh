#!/usr/bin/env bash
# lbw_ladder.sh <tag> <cfg>...: the MX scope ladder end to end (docs/perf/MXFP8_VISION.md), one config after the other
# on the same pod and devices (kiro_mx4/e2e.sh: GEN = last of BENCH_RUNS warm passes, VAE = faster of 2 decodes),
# each with the gate dumps (GATE=1 -> perf/e2e/gate.sh vs the CPU fp32 rollout) unless NOGATE=1.
# cfg: bf16 | mx_ffn | mx_lin (all block Linears) | fp8_lin (trn2: all block Linears in scaled FP8) ; layout from LAYOUT=c4 (TP4 x CP4, 16 ranks) | c8 (TP4 x CP8, 32 ranks)
# Both designs get the same flags: F4 = the 4-chip validated set (kiro_mx4/RESULTS.md rows 2-5), MX flags are no-ops
# when the Linears are bf16. Extra K=V overrides: EXTRA="K=V ...".
set -uo pipefail
cd /work/lingbot
tag="${1:?tag}"; shift
F4="LINGBOT_MEMLOG=1 LINGBOT_MX_FAST_DMA=1 LINGBOT_MX_TUNED=1 LINGBOT_LIN_MX_SKIP= LINGBOT_CTE_CHAIN=1 LINGBOT_V_TOKEN_MAJOR=1
LINGBOT_CTE_QPAD=32 LINGBOT_CROSS_DEDUP=128 LINGBOT_POST_LEAN=1 LINGBOT_KV_REUSE=1 LINGBOT_START_OVERLAP=4
LINGBOT_FILM_SHARD=1 LINGBOT_SCHED_FUSE=1 LINGBOT_GC_OFF=1"
case "${LAYOUT:-c4}" in
  c4) LAY="NPROC=16 TP=4 CP=4 GEN_VIS=0-15 VAE_VIS=0-15" ;;
  c8) LAY="NPROC=32 TP=4 CP=8 GEN_VIS=0-31 VAE_VIS=0-31" ;;
esac
for cfg in "$@"; do
  case "$cfg" in
    bf16)   MX="LINGBOT_FFN_MX=0 LINGBOT_LIN_MX=0" ;;
    mx_ffn) MX="LINGBOT_FFN_MX=1 LINGBOT_LIN_MX=0" ;;
    mx_lin) MX="LINGBOT_FFN_MX=1 LINGBOT_LIN_MX=1" ;;
    # trn2: the MX call sites on the scaled FP8 double_row kernel (kernels/fp8_mm.py, docs/perf/MXFP8_TRN2.md); the
    # cc flag comes from LINGBOT_CC_EXTRA=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3 (kiro_mx4/common.sh)
    fp8_lin) MX="LINGBOT_FFN_MX=1 LINGBOT_LIN_MX=1 LINGBOT_MX_BACKEND=fp8 UNSAFE_FP8FNCAST=1" ;;
    *) echo "unknown cfg $cfg"; continue ;;
  esac
  name="${tag}_${LAYOUT:-c4}_${cfg}"
  if [ "${PROFILE:-0}" = 1 ]; then   # perf/e2e/profile.sh (system trace, attribution, NEFF+NTFF pairs) of this config
    # shellcheck disable=SC2086
    ( source kiro_mx4/common.sh; for kv in $F4 $MX $LAY ${EXTRA:-}; do export "$kv"; done
      export NEURON_RT_VISIBLE_CORES="$GEN_VIS"; mkdir -p "/work/out/e2e/$name"
      CFG_DIR="/work/out/e2e/$name" bash perf/e2e/profile.sh > "/work/out/e2e/$name/profile.log" 2>&1
      echo "PROFILED $name exit=$?"; tail -12 "/work/out/e2e/$name/prof/pairs_summary.txt" 2>/dev/null )
    continue
  fi
  # shellcheck disable=SC2086
  GATE=$([ "${NOGATE:-0}" = 1 ] && echo 0 || echo 1) bash kiro_mx4/e2e.sh "$name" $F4 $MX $LAY ${EXTRA:-}
  # device memory per rank: the generate.py [MEM] lines if any
  grep -aE "\[MEM\]|peak" "/work/out/e2e/$name/gen.log" | tail -3
done
