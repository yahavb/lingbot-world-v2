#!/usr/bin/env bash
# trn2_prof_pods.sh [apply|delete]: PROFILE=1 runs (perf/e2e/profile.sh via lbw_ladder.sh) of the 4-chip bf16 and
# FP8 v4 configs on KEEP-ray, side by side (docs/perf/MXFP8_TRN2.md). Always --context keep-ray.
set -euo pipefail
ACT="${1:-apply}"
cd "$(dirname "$0")"
A=${NODE_A:-ip-192-168-120-109.ap-southeast-4.compute.internal}
render() {   # cfg tag ccx extra
  local cfg=$1 tag=$2 ccx=$3 ex=$4 suf
  suf="_${tag#${cfg}_}"
  sed -e "s/__LAYOUT__/c4/g" -e "s/__TAGDNS__/${tag//_/-}/g" -e "s/__TAGSUF__/$suf/g" -e "s/__TAG__/$tag/g" \
      -e "s/__CFG__/$cfg/g" -e "s/__NODE__/$A/g" -e "s/__CLAIM__/l-lnc2/g" -e "s|__CCX__|$ccx|g" -e "s|__EXTRA__|$ex|g" \
      -e "s|LAYOUT=c4 bash perf/mxv/lbw_ladder.sh|PROFILE=1 LAYOUT=c4 bash perf/mxv/lbw_ladder.sh|" \
      trn2-lbw-pod.tmpl.yaml | kubectl --context keep-ray "$ACT" -f -
}
render bf16 bf16_prof "" "LINGBOT_CTE_SCALAR_ROWMAX=0"
render fp8_lin fp8_lin_v4prof "--experimental-unsafe-fp8e4m3fn-as-fp8e4m3" "LINGBOT_CTE_SCALAR_ROWMAX=0 LINGBOT_FP8_KERNEL=v4"
