#!/usr/bin/env bash
# trn2_acc_pods.sh [apply|delete]: 8-chip FP8 v4 accuracy variants on KEEP-ray (docs/perf/MXFP8_TRN2.md): which Linears
# stay bf16 so the CPU fp32 gate passes. Always --context keep-ray. EXTRA is exported last (overrides F4 / cfg).
set -euo pipefail
ACT="${1:-apply}"
cd "$(dirname "$0")"
B=${NODE_B:-ip-192-168-121-58.ap-southeast-4.compute.internal}
C=${NODE_C:-ip-192-168-99-56.ap-southeast-4.compute.internal}
CC="--experimental-unsafe-fp8e4m3fn-as-fp8e4m3"
BASE="LINGBOT_CTE_SCALAR_ROWMAX=0 LINGBOT_FP8_KERNEL=v4"
render() {   # tag node extra
  local tag=$1 node=$2 ex=$3
  sed -e "s/__LAYOUT__/c8/g" -e "s/__TAGDNS__/${tag//_/-}/g" -e "s/__TAGSUF__/_${tag#fp8_lin_}/g" -e "s/__TAG__/$tag/g" \
      -e "s/__CFG__/fp8_lin/g" -e "s/__NODE__/$node/g" -e "s/__CLAIM__/xl-lnc2/g" -e "s|__CCX__|$CC|g" \
      -e "s|__EXTRA__|$BASE $ex|g" trn2-lbw-pod.tmpl.yaml | kubectl --context keep-ray "$ACT" -f -
}
render fp8_lin_skip3 "$B" "LINGBOT_LIN_MX_SKIP=self_attn.o:cross_attn.o:cam_injector_layer2"   # trn3's 8-chip skip set
render fp8_lin_ffnonly "$B" "LINGBOT_LIN_MX=0"                                                  # FP8 FFN, bf16 attention
render fp8_lin_linonly "$C" "LINGBOT_FFN_MX=0"                                                  # FP8 attention, bf16 FFN
