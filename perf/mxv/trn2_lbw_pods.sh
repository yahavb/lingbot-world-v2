#!/usr/bin/env bash
# trn2_lbw_pods.sh [apply|delete]: the LingBot e2e pods on KEEP-ray (docs/perf/MXFP8_TRN2.md), all at once.
# Always --context keep-ray (never the user's current context). One row per pod: layout cfg tag node claim cc-extra.
# tag = cfg, or cfg plus a variant (fp8auto = bf16 Linears compiled with neuronx-cc FP8 auto-cast).
set -euo pipefail
ACT="${1:-apply}"
cd "$(dirname "$0")"
KC="kubectl --context keep-ray"
A=${NODE_A:-ip-192-168-120-109.ap-southeast-4.compute.internal}
B=${NODE_B:-ip-192-168-121-58.ap-southeast-4.compute.internal}
FP8="--auto-cast=matmult --auto-cast-type=fp8_e4m3"
while IFS='|' read -r lay cfg tag node claim ccx; do
  [ -z "$lay" ] && continue
  suf=""; [ "$tag" != "$cfg" ] && suf="_${tag#${cfg}_}"
  sed -e "s/__LAYOUT__/$lay/g" -e "s/__TAGDNS__/${tag//_/-}/g" -e "s/__TAGSUF__/$suf/g" -e "s/__TAG__/$tag/g" \
      -e "s/__CFG__/$cfg/g" -e "s/__NODE__/$node/g" -e "s/__CLAIM__/$claim/g" -e "s|__CCX__|$ccx|g" \
    trn2-lbw-pod.tmpl.yaml | $KC "$ACT" -f -
done <<ROWS
c4|bf16|bf16|$A|l-lnc2|
c4|mx_lin|mx_lin|$A|l-lnc2|
c4|bf16|bf16_fp8auto|$A|l-lnc2|$FP8
c8|bf16|bf16|$B|xl-lnc2|
c8|mx_lin|mx_lin|$B|xl-lnc2|
ROWS
