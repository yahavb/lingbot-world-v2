#!/usr/bin/env bash
# trn2_lbw_pods.sh [apply|delete]: the LingBot e2e pods on KEEP-ray (docs/perf/MXFP8_TRN2.md), all at once.
# Always --context keep-ray (never the user's current context). One row per pod: layout cfg tag node claim cc-extra.
# tag = cfg, or cfg plus a variant. mx_lin is not listed: MXFP8 does not run on trn2 (float8_e8m0fnu unsupported);
# compiler FP8 auto-cast is a no-op on bf16 matmuls (microbench), so it is not listed either.
set -euo pipefail
ACT="${1:-apply}"
cd "$(dirname "$0")"
KC="kubectl --context keep-ray"
A=${NODE_A:-ip-192-168-120-109.ap-southeast-4.compute.internal}
B=${NODE_B:-ip-192-168-121-58.ap-southeast-4.compute.internal}
# trn2: LINGBOT_CTE_SCALAR_ROWMAX=1 (in env_lnc2_mx.sh) uses nisa.activate2, NeuronCore-v4 only -> off on trn2
T2="LINGBOT_CTE_SCALAR_ROWMAX=0"
F8CC="--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
# done (results in docs/perf/MXFP8_TRN2.md): c4|bf16|bf16|$A|l-lnc2||$T2 (11.91 fps); c8 bf16 does not load (OOM)
while IFS='|' read -r lay cfg tag node claim ccx extra; do
  [ -z "$lay" ] && continue
  suf=""; [ "$tag" != "$cfg" ] && suf="_${tag#${cfg}_}"
  sed -e "s/__LAYOUT__/$lay/g" -e "s/__TAGDNS__/${tag//_/-}/g" -e "s/__TAGSUF__/$suf/g" -e "s/__TAG__/$tag/g" \
      -e "s/__CFG__/$cfg/g" -e "s/__NODE__/$node/g" -e "s/__CLAIM__/$claim/g" -e "s|__CCX__|$ccx|g" -e "s|__EXTRA__|$extra|g" \
    trn2-lbw-pod.tmpl.yaml | $KC "$ACT" -f -
done <<ROWS
c4|fp8_lin|fp8_lin|$A|l-lnc2|$F8CC|$T2
c8|fp8_lin|fp8_lin|$B|xl-lnc2|$F8CC|$T2
c4|fp8_lin|fp8_lin_v4|$A|l-lnc2|$F8CC|$T2 LINGBOT_FP8_KERNEL=v4
c8|fp8_lin|fp8_lin_v4|$B|xl-lnc2|$F8CC|$T2 LINGBOT_FP8_KERNEL=v4
ROWS
