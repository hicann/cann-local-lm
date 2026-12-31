#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
#
# Reproducible OMC export script for Qwen4-35B-A3B v70 (edgemoe-real-mobile@v0.2.0,
# KirinX90 / dav-l300, P/D-Decoupled Tri-IP + FlexAda AW4_B128/W3_G128 + KV4_HAD16 256K):
#   Decode (3 OMCs):
#     1. dec70_full41_s1_s8.omc   (EmoeQ4Full41, 47-in Mega-OMC: Target+DF2 + AW4_B128/W3_G128 + Async PLE)
#     2. dec70_df2_5l.omc         (EmoeDf2Fused, 6-in: 5L DFlash2 G2 W4G128 Turbo fused LM)
#     3. dec70_ar_s1.omc          (EmoeQ4Full41, 44-in: Standalone pure AR S=1 + Wave-B Async PLE)
#   Prefill (6 OMCs, Tri-IP NPU + 12T CPU + Maleoon 916 OpenCL):
#     4. pf70_hc_ap.omc           (Pf70HcAp:     mHC + PLE + AW4_B128 Attention AP)
#     5. pf70_gdn_ao.omc          (Pf70GdnAo:    GDN WY + AW4_B128 AO projection)
#     6. pf70_qsa_ao.omc          (Pf70QsaAo:    FlashAttention-2 QSA + 256K KV4 subMode 5/6 + AO)
#     7. pf70_ffn_moe.omc         (Pf70FfnMoe:   FFN Front + W3_G128/SymW4 Routed MoE + SharedFFN)
#     8. pf70_df2_ctx.omc         (Pf70Df2Ctx:   DFlash2 G2 2048-slot circular KV context)
#     9. pf70_outhc_lm.omc        (Pf70OuthcLm:  Terminal OutHC + 248,320-vocab LM-Head + argmax)
#
# Usage:
#   source /path/to/cann-9.3.0/set_env.sh
#   bash cann_local_lm/converter/qwen4_v68/export_omc.sh \
#     --out-dir ./out_omc \
#     --target all|decode|ar_s1|dflash2|prefill
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOC_VERSION="${SOC_VERSION:-KirinX90}"
ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT:-$(echo "${SOC_VERSION}" | tr '[:upper:]' '[:lower:]')}"
CANN="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
WORK_DIR="${WORK_DIR:-/tmp/qwen4_v70_omc_build}"
OUT_DIR="${HERE}/out_omc"
TARGET="all"
RUN_AUDIT=1

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir)   OUT_DIR="$2"; shift 2 ;;
        --work-dir)  WORK_DIR="$2"; shift 2 ;;
        --target)    TARGET="$2"; shift 2 ;;
        --soc)       SOC_VERSION="$2"; ASCEND_COMPUTE_UNIT="$(echo "$2" | tr '[:upper:]' '[:lower:]')"; shift 2 ;;
        --no-audit)  RUN_AUDIT=0; shift ;;
        -h|--help)
            sed -n '1,24p' "$0"
            exit 0
            ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -f "${CANN}/bin/setenv.bash" ]]; then
    # shellcheck disable=SC1091
    source "${CANN}/bin/setenv.bash" >/dev/null 2>&1 || true
elif [[ -f "${CANN}/set_env.sh" ]]; then
    # shellcheck disable=SC1091
    source "${CANN}/set_env.sh" >/dev/null 2>&1 || true
fi
export ASCEND_HOME_PATH="${CANN}"
export ASCEND_INSTALL_PATH="${CANN}"
export ASCEND_OPP_PATH="${CANN}/opp"
mkdir -p "${OUT_DIR}" "${WORK_DIR}"

clear_kernel_cache() {
    rm -rf "${HOME}/atc_data/kernel_cache/${SOC_VERSION}"/*emoe* \
           "${HOME}/atc_data/kernel_cache/${SOC_VERSION}"/*pf70* 2>/dev/null || true
    rm -rf ./kernel_meta* 2>/dev/null || true
}

audit_omc() {
    local kernel_src="$1"
    local omc_file="$2"
    if [[ "${RUN_AUDIT}" -eq 1 ]] && [[ -f "${HERE}/scripts/audit_dav_l300_omc.py" ]]; then
        local objdump_arg=()
        if [[ -x "${CANN}/tools/bisheng_compiler/bin/llvm-objdump" ]]; then
            objdump_arg=(--objdump "${CANN}/tools/bisheng_compiler/bin/llvm-objdump")
        fi
        python3 "${HERE}/scripts/audit_dav_l300_omc.py" \
            --strict-omc --fail-on-warn --allow-legacy-m-mte1 0 \
            "${kernel_src}" "${omc_file}" "${objdump_arg[@]}"
    fi
}

build_dec70_full41() {
    local out_name="dec70_full41_s1_s8.omc"
    local proj_dir="${WORK_DIR}/proj_dec70_full41"
    local tmp_out="${WORK_DIR}/atc_dec70_full41"

    echo "=== [dec70_full41] Building 47-in Mega-OMC EmoeQ4Full41 ==="
    rm -rf "${proj_dir}" "${tmp_out}"
    mkdir -p "${tmp_out}"
    cp -a "${HERE}/ascendc_op_proj" "${proj_dir}"
    cp -f "${HERE}/kernels/"dec70_*.inl "${proj_dir}/op_kernel/"
    cp -f "${HERE}/kernels/dec70_full41_s1_s8.cpp" "${proj_dir}/op_kernel/emoe_q4_full41.cpp"

    (cd "${proj_dir}" && ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}" bash ./build.sh)
    local opp_run
    opp_run="$(find "${proj_dir}/build_out" -maxdepth 1 -name 'custom_opp_*.run' | head -n 1)"
    chmod +x "${opp_run}"
    "${opp_run}" --quiet --install-path="${CANN}/opp"
    export ASCEND_CUSTOM_OPP_PATH="${CANN}/opp/vendors/emoe_q4_full41"
    if [[ -d "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" ]]; then
        chmod -R u+w "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" 2>/dev/null || true
        cp -f "${HERE}/kernels/"dec70_*.inl "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic/"
    fi

    clear_kernel_cache
    atc --singleop="${proj_dir}/q4_full41_16m.json" --soc_version="${SOC_VERSION}" --output="${tmp_out}"

    local produced
    produced="$(find "${tmp_out}" -maxdepth 2 -type f \( -name '*.omc' -o -name '*.om' \) | head -n 1)"
    cp -f "${produced}" "${OUT_DIR}/${out_name}"
    echo "  -> ${OUT_DIR}/${out_name} ($(wc -c < "${OUT_DIR}/${out_name}") B)"
    audit_omc "${proj_dir}/op_kernel/emoe_q4_full41.cpp" "${OUT_DIR}/${out_name}"
}

build_dec70_ar_s1() {
    local out_name="dec70_ar_s1.omc"
    local proj_dir="${WORK_DIR}/proj_dec70_ar_s1"
    local tmp_out="${WORK_DIR}/atc_dec70_ar_s1"

    echo "=== [dec70_ar_s1] Building 44-in Standalone Pure AR S=1 OMC ==="
    rm -rf "${proj_dir}" "${tmp_out}"
    mkdir -p "${tmp_out}"
    cp -a "${HERE}/ascendc_op_proj_ar_s1" "${proj_dir}"
    cp -f "${HERE}/kernels/ar_s1/"ar_s1_*.inl "${proj_dir}/op_kernel/"
    cp -f "${HERE}/kernels/ar_s1/dec70_ar_s1.cpp" "${proj_dir}/op_kernel/emoe_q4_full41.cpp"

    (cd "${proj_dir}" && ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}" bash ./build.sh)
    local opp_run
    opp_run="$(find "${proj_dir}/build_out" -maxdepth 1 -name 'custom_opp_*.run' | head -n 1)"
    chmod +x "${opp_run}"
    "${opp_run}" --quiet --install-path="${CANN}/opp"
    export ASCEND_CUSTOM_OPP_PATH="${CANN}/opp/vendors/emoe_q4_full41"
    if [[ -d "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" ]]; then
        chmod -R u+w "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" 2>/dev/null || true
        cp -f "${HERE}/kernels/ar_s1/"ar_s1_*.inl "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic/"
    fi

    clear_kernel_cache
    atc --singleop="${proj_dir}/q4_full41_16m.json" --soc_version="${SOC_VERSION}" --output="${tmp_out}"

    local produced
    produced="$(find "${tmp_out}" -maxdepth 2 -type f \( -name '*.omc' -o -name '*.om' \) | head -n 1)"
    cp -f "${produced}" "${OUT_DIR}/${out_name}"
    echo "  -> ${OUT_DIR}/${out_name} ($(wc -c < "${OUT_DIR}/${out_name}") B)"
    audit_omc "${proj_dir}/op_kernel/emoe_q4_full41.cpp" "${OUT_DIR}/${out_name}"
}

build_dec70_df2() {
    local out_name="dec70_df2_5l.omc"
    local proj_dir="${WORK_DIR}/proj_dec70_df2"
    local tmp_out="${WORK_DIR}/atc_dec70_df2"

    echo "=== [dec70_df2] Building 6-in EmoeDf2Fused ==="
    rm -rf "${proj_dir}" "${tmp_out}"
    mkdir -p "${tmp_out}"
    cp -a "${HERE}/ascendc_op_proj_df2" "${proj_dir}"
    cp -f "${HERE}/kernels/"dec70_df2_*.inl "${proj_dir}/op_kernel/"
    cp -f "${HERE}/kernels/dec70_df2_5l.cpp" "${proj_dir}/op_kernel/emoe_df2_fused.cpp"

    (cd "${proj_dir}" && ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}" bash ./build.sh)
    local opp_run
    opp_run="$(find "${proj_dir}/build_out" -maxdepth 1 -name 'custom_opp_*.run' | head -n 1)"
    chmod +x "${opp_run}"
    "${opp_run}" --quiet --install-path="${CANN}/opp"
    export ASCEND_CUSTOM_OPP_PATH="${CANN}/opp/vendors/df2_v68_turbo"
    if [[ -d "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" ]]; then
        chmod -R u+w "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" 2>/dev/null || true
        cp -f "${HERE}/kernels/"dec70_df2_*.inl "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic/"
    fi

    clear_kernel_cache
    atc --singleop="${proj_dir}/emoe_df2_fused.json" --soc_version="${SOC_VERSION}" --output="${tmp_out}"

    local produced
    produced="$(find "${tmp_out}" -maxdepth 2 -type f \( -name '*.omc' -o -name '*.om' \) | head -n 1)"
    cp -f "${produced}" "${OUT_DIR}/${out_name}"
    echo "  -> ${OUT_DIR}/${out_name} ($(wc -c < "${OUT_DIR}/${out_name}") B)"
    audit_omc "${proj_dir}/op_kernel/emoe_df2_fused.cpp" "${OUT_DIR}/${out_name}"
}

build_pf70_all() {
    local proj_dir="${WORK_DIR}/proj_pf70"

    echo "=== [pf70] Building all 6 Prefill OMCs (KV4_HAD16 256K + AW4_B128) ==="
    rm -rf "${proj_dir}"
    cp -a "${HERE}/ascendc_op_proj_pf70" "${proj_dir}"
    cp -f "${HERE}/kernels/pf70_common_isa.h" \
          "${HERE}/kernels/pf70_hc_isa.h" \
          "${HERE}/kernels/pf70_m6_isa.h" \
          "${HERE}/kernels/pf70_m6_hc.h" \
          "${HERE}/kernels/"pf70_*.inl \
          "${proj_dir}/op_kernel/"
    for op in pf70_hc_ap pf70_gdn_ao pf70_qsa_ao pf70_ffn_moe pf70_df2_ctx pf70_outhc_lm; do
        cp -f "${HERE}/kernels/${op}.cpp" "${proj_dir}/op_kernel/${op}.cpp"
    done

    (cd "${proj_dir}" && ASCEND_COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT}" bash ./build.sh)
    local opp_run
    opp_run="$(find "${proj_dir}/build_out" -maxdepth 1 -name 'custom_opp_*.run' | head -n 1)"
    chmod +x "${opp_run}"
    "${opp_run}" --quiet --install-path="${CANN}/opp"
    export ASCEND_CUSTOM_OPP_PATH="${CANN}/opp/vendors/pf70_ops"
    if [[ -d "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" ]]; then
        chmod -R u+w "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic" 2>/dev/null || true
        cp -f "${HERE}/kernels/"pf70_*.inl "${HERE}/kernels/"pf70_*_isa.h "${HERE}/kernels/pf70_m6_hc.h" \
              "${ASCEND_CUSTOM_OPP_PATH}/op_impl/ai_core/tbe/impl/dynamic/"
    fi

    for op in pf70_hc_ap pf70_gdn_ao pf70_qsa_ao pf70_ffn_moe pf70_df2_ctx pf70_outhc_lm; do
        local tmp_out="${WORK_DIR}/atc_${op}"
        rm -rf "${tmp_out}"
        mkdir -p "${tmp_out}"
        clear_kernel_cache
        atc --singleop="${proj_dir}/${op}.json" --soc_version="${SOC_VERSION}" --output="${tmp_out}"
        local produced
        produced="$(find "${tmp_out}" -maxdepth 2 -type f \( -name '*.omc' -o -name '*.om' \) | head -n 1)"
        local out_name="${op}.omc"
        cp -f "${produced}" "${OUT_DIR}/${out_name}"
        echo "  -> ${OUT_DIR}/${out_name} ($(wc -c < "${OUT_DIR}/${out_name}") B)"
        audit_omc "${proj_dir}/op_kernel/${op}.cpp" "${OUT_DIR}/${out_name}"
    done
}

case "${TARGET}" in
    all|all256k|all32k|all16k)
        build_dec70_full41
        build_dec70_df2
        build_dec70_ar_s1
        build_pf70_all
        ;;
    decode|decode32k|decode16k)    build_dec70_full41 ;;
    ar_s1)                         build_dec70_ar_s1 ;;
    dflash2|dflash232k|dflash216k) build_dec70_df2 ;;
    prefill|prefill32k|prefill16k) build_pf70_all ;;
    *)
        echo "ERROR: unknown --target '${TARGET}'" >&2
        exit 1
        ;;
esac

echo "=== Computing OMC SHA-256 sums ==="
(
    cd "${OUT_DIR}"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum ./*.omc | tee SHA256SUMS_OMC.txt
    else
        shasum -a 256 ./*.omc | tee SHA256SUMS_OMC.txt
    fi
)
echo "=== v0.2.0 9-OMC export complete: ${OUT_DIR} ==="
