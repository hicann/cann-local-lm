#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
#
# Reproducible weight + DFlash2 G2 + Sparse Indexer + tokenizer/meta export pipeline
# for Qwen4-35B-A3B v70 (edgemoe-real-mobile@v0.2.0, KirinX90) with SHA-256 manifest.
#
# Usage (Recommended v0.2.0: TAP Low-IO v2 FlexAda AW4_B128 + W3_G128 TOC v7 + DF2 G2 W4G128):
#   bash cann_local_lm/converter/qwen4_v68/export_weights.sh \
#     --mode tap_lowio_v2_aw4 --ctx 256k \
#     --qwen-dir /path/to/Qwen4-35B-A3B-TAP-LowIO-v2 \
#     --df2-dir /path/to/DFlash2-G2-ckpt \
#     --out-dir ./out_qwen4_v70_v020
#
# Usage (Compatible: W3_G128 TOC v6 or AutoRound SymW4 W8_G256 TOC v4):
#   bash cann_local_lm/converter/qwen4_v68/export_weights.sh \
#     --mode w3_g128|w8_g256 --ctx 256k \
#     --qwen-dir /path/to/Qwen4-35B-A3B \
#     --out-dir ./out_qwen4_v70_weights
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PACKERS="${HERE}/packers"

MODE="tap_lowio_v2_aw4"
CTX="256k"
QWEN_DIR="/path/to/Qwen4-35B-A3B"
DF2_DIR=""
AR_DIR=""
OUT_DIR="./out_qwen4_v70_weights"
DEVICE_ROOT="/data/local/tmp/qwen4_v70"
WORKERS="${WORKERS:-8}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)        MODE="$2"; shift 2 ;;
        --ctx)         CTX="$2"; shift 2 ;;
        --qwen-dir)    QWEN_DIR="$2"; shift 2 ;;
        --df2-dir)     DF2_DIR="$2"; shift 2 ;;
        --ar-dir)      AR_DIR="$2"; shift 2 ;;
        --out-dir)     OUT_DIR="$2"; shift 2 ;;
        --device-root) DEVICE_ROOT="$2"; shift 2 ;;
        --workers)     WORKERS="$2"; shift 2 ;;
        -h|--help)     sed -n '1,23p' "$0"; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "${OUT_DIR}"

if [[ "${MODE}" == "tap_lowio_v2_aw4" ]]; then
    echo "=== [1/3] Packing TAP Low-IO v2 FlexAda AW4_B128 + W3_G128_MTAIL (TOC v7, 13.58 GiB) ==="
    python3 "${PACKERS}/pack_tap_lowio_v2_aw4.py" \
        --src-dir "${QWEN_DIR}" \
        --out-dir "${OUT_DIR}/t00_w3_g128_lowio_v2" \
        --workers "${WORKERS}"
    echo "=== [2/3] Packing DFlash2 G2 W4G128 (Package::T57) ==="
    if [[ -n "${DF2_DIR}" ]]; then
        python3 "${PACKERS}/pack_df2_g2_w4g128.py" \
            --src-dir "${DF2_DIR}" \
            --out-dir "${OUT_DIR}/t00_w3_g128_lowio_v2"
    else
        echo "  Note: --df2-dir omitted; stage df2_g2_aw4g128_bank.bin, df2_g2_fp32_aux.bin, df2_g2_selector_q8.bin under ${OUT_DIR}/t00_w3_g128_lowio_v2/."
    fi
    echo "=== [3/3] Packing Native Sparse QSA Indexer (ar_sparse_indexer.bin) ==="
    python3 "${PACKERS}/pack_sparse_indexer.py" --out "${OUT_DIR}/ar_sparse_indexer.bin"
elif [[ "${MODE}" == "w3_g128" ]]; then
    echo "=== [1/3] Packing W3_G128_MTAIL TOC v6 banks (13.54 GiB) ==="
    python3 "${PACKERS}/pack_tap_lowio_v2_w3.py" \
        --src-dir "${QWEN_DIR}" \
        --out-dir "${OUT_DIR}/t00_w3_g128_v70" \
        --workers "${WORKERS}"
    echo "=== [2/3] Packing DFlash2 Hybrid v2 bank + aux ==="
    python3 "${PACKERS}/pack_df2_hybrid_v64.py"
    echo "=== [3/3] Packing Native Sparse QSA Indexer (ar_sparse_indexer.bin) ==="
    python3 "${PACKERS}/pack_sparse_indexer.py" --out "${OUT_DIR}/ar_sparse_indexer.bin"
elif [[ "${MODE}" == "w8_g256" ]]; then
    echo "=== [1/3] Packing AutoRound W8_G256 (ar_toc.bin ver=4, 16.95 GiB) ==="
    mkdir -p "${OUT_DIR}/w8_g256"
    python3 "${PACKERS}/pack_w8_g256_banks.py" \
        --mode autoround \
        --out-dir "${OUT_DIR}/w8_g256" \
        --workers "${WORKERS}"
    echo "=== [2/3] Packing DFlash2 Hybrid v2 bank + aux ==="
    python3 "${PACKERS}/pack_df2_hybrid_v64.py"
    echo "=== [3/3] Packing Native Sparse QSA Indexer (ar_sparse_indexer.bin) ==="
    python3 "${PACKERS}/pack_sparse_indexer.py" --out "${OUT_DIR}/ar_sparse_indexer.bin"
else
    echo "ERROR: unsupported --mode '${MODE}' (expected tap_lowio_v2_aw4, w3_g128, or w8_g256)" >&2
    exit 1
fi

echo "=== Exporting cann_local_lm tokenizer.json, model.json, testcase.json ==="
python3 "${HERE}/export_meta_and_tokenizer.py" \
    --hf-dir "${QWEN_DIR}" \
    --out-dir "${OUT_DIR}" \
    --device-root "${DEVICE_ROOT}" \
    --mode "${MODE}" \
    --ctx "${CTX}"

echo "=== Generating SHA256SUMS_WEIGHTS.txt ==="
(
    cd "${OUT_DIR}"
    HASH_CMD="sha256sum"
    command -v sha256sum >/dev/null 2>&1 || HASH_CMD="shasum -a 256"
    find . -type f \( -name '*.bin' -o -name '*.json' \) | sort | xargs ${HASH_CMD} > SHA256SUMS_WEIGHTS.txt
)
echo "=== Weight export complete: ${OUT_DIR} ==="
