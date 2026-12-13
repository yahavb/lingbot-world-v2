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
render() {   # tag node extra [layout claim]
  local tag=$1 node=$2 ex=$3 lay=${4:-c8} claim=${5:-xl-lnc2}
  sed -e "s/__LAYOUT__/$lay/g" -e "s/__TAGDNS__/${tag//_/-}/g" -e "s/__TAGSUF__/_${tag#fp8_lin_}/g" -e "s/__TAG__/$tag/g" \
      -e "s/__CFG__/fp8_lin/g" -e "s/__NODE__/$node/g" -e "s/__CLAIM__/$claim/g" -e "s|__CCX__|$CC|g" \
      -e "s|__EXTRA__|$BASE $ex|g" trn2-lbw-pod.tmpl.yaml | kubectl --context keep-ray "$ACT" -f -
}
# ONLY=skip|dn|ref|attr|nsa8|mix8 (required): which group to render
case "${ONLY:?set ONLY=skip|dn|ref|attr|nsa8|mix8}" in
skip)
render fp8_lin_skip3 "$B" "LINGBOT_LIN_MX_SKIP=self_attn.o:cross_attn.o:cam_injector_layer2"   # trn3's 8-chip skip set
render fp8_lin_ffnonly "$B" "LINGBOT_LIN_MX=0"                                                  # FP8 FFN, bf16 attention
render fp8_lin_linonly "$C" "LINGBOT_FFN_MX=0"   # same as all: LIN_MX implies FFN_MX (frames byte-identical to v4)
;;
dn)  # CPU fp32 sim (perf/mxv/fp8_layer_err.py): all-but-ffn.2 c0s0 0.034 vs all 0.045
render fp8_lin_dnbf "$B" "LINGBOT_FFN_DOWN_BF16=1"                                             # ffn.2 bf16
render fp8_lin_dnbf4 "$C" "LINGBOT_FFN_DOWN_BF16=1" c4 l-lnc2                                  # same, 4 chips
;;
ref)  # control: the fp8_lin path with exact bf16 matmuls (kernels/ffn_mx.py bf16ref); 4 chips (bf16 does not fit 8)
render fp8_lin_bfref4 "$C" "LINGBOT_MX_BACKEND=bf16ref" c4 l-lnc2
;;
attr)  # device attribution at 4 chips: which Linear group carries the FP8 c0s0 error (CPU sim and device disagree)
render fp8_lin_ncam4 "$B" "LINGBOT_LIN_MX_SKIP=cam_injector_layer1:cam_injector_layer2:cam_scale_layer:cam_shift_layer" c4 l-lnc2
render fp8_lin_nsa4 "$B" "LINGBOT_LIN_MX_SKIP=self_attn.q:self_attn.k:self_attn.v:self_attn.o" c4 l-lnc2
render fp8_lin_nca4 "$B" "LINGBOT_LIN_MX_SKIP=cross_attn.q:cross_attn.k:cross_attn.v:cross_attn.o" c4 l-lnc2
render fp8_lin_ffn4 "$C" "LINGBOT_LIN_MX=0" c4 l-lnc2
render fp8_lin_up4 "$C" "LINGBOT_LIN_MX=0 LINGBOT_FFN_DOWN_BF16=1" c4 l-lnc2
;;
nsa8)  # 4-chip attribution: self-attn bf16 c0 0.032 (pass G0), ffn.0-only 0.028 (+G1); the 8-chip candidate
render fp8_lin_nsa8 "$C" "LINGBOT_LIN_MX_SKIP=self_attn.q:self_attn.k:self_attn.v:self_attn.o"
;;
mix8)  # nsa8: 18.26 fps, c0 0.045 PASS, video 20.37 dB FAIL -> fewer FP8 Linears, still fitting 8 chips
render fp8_lin_nsadn8 "$B" "LINGBOT_LIN_MX_SKIP=self_attn.q:self_attn.k:self_attn.v:self_attn.o LINGBOT_FFN_DOWN_BF16=1"
render fp8_lin_nsaca8 "$C" "LINGBOT_LIN_MX_SKIP=self_attn.q:self_attn.k:self_attn.v:self_attn.o:cross_attn.q:cross_attn.k:cross_attn.v:cross_attn.o"
;;
esac
