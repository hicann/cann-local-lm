#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""Generate cann_local_lm model.json, testcase.json and tokenizer.json for Qwen4-35B-A3B v70 (v0.2.0)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export cann_local_lm model.json, testcase.json and tokenizer.json for Qwen4 v70 (v0.2.0)."
    )
    parser.add_argument(
        "--hf-dir",
        required=True,
        help="HuggingFace Qwen4-35B-A3B directory containing tokenizer.json",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Local output directory for model.json / testcase.json / tokenizer.json",
    )
    parser.add_argument(
        "--device-root",
        default="/data/local/tmp/qwen4_v70",
        help="On-device root directory",
    )
    parser.add_argument(
        "--mode",
        choices=("tap_lowio_v2_aw4", "w3_g128", "w8_g256"),
        default="tap_lowio_v2_aw4",
        help="Weight package mode",
    )
    parser.add_argument(
        "--ctx",
        choices=("256k", "32k", "16k"),
        default="256k",
        help="Context window (256k=262144)",
    )
    parser.add_argument(
        "--decode-mode",
        choices=("b8_selector", "b6_selector", "b8_unary", "ar"),
        default="b8_selector",
        help="Default v70 decode mode",
    )
    parser.add_argument(
        "--sparse-qsa",
        choices=("auto", "strict", "off"),
        default="auto",
        help="QSA mode (auto=sparse for >4K / KV4 256K)",
    )
    parser.add_argument(
        "--offload-slots",
        type=int,
        default=0,
        help="0=auto (256 on HAD-W32, 144 on HAD-W24); 128..224 forces W24 O_DIRECT offload",
    )
    args = parser.parse_args()

    hf_dir = Path(args.hf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_tok = hf_dir / "tokenizer.json"
    if not src_tok.is_file():
        raise FileNotFoundError(f"tokenizer.json not found under {hf_dir}")
    dst_tok = out_dir / "tokenizer.json"
    if src_tok.resolve() != dst_tok.resolve():
        shutil.copy2(src_tok, dst_tok)

    root = args.device_root.rstrip("/")
    max_io = 262144 if args.ctx == "256k" else (32768 if args.ctx == "32k" else 18432)
    if args.mode == "tap_lowio_v2_aw4":
        weight_subdir = f"{root}/t00_w3_g128_lowio_v2"
        df2_dir = weight_subdir
    elif args.mode == "w3_g128":
        weight_subdir = f"{root}/t00_w3_g128_v70"
        df2_dir = root
    else:
        weight_subdir = f"{root}/w8_g256"
        df2_dir = root

    omc_dir = f"{root}/omc_v020"
    decode_omc = f"{omc_dir}/dec70_full41_s1_s8.omc"
    prefill_omc = f"{omc_dir}/pf70_hc_ap.omc"

    model_json = {
        "model_config": {
            "model_type": "qwen4_v70",
            "max_io_tokens": max_io,
            "pad_token_id": 248044,
            "v70_config": {
                "weight_format": args.mode,
                "decode_mode": args.decode_mode,
                "sparse_qsa": args.sparse_qsa,
                "base_dir": root,
                "omc_dir": omc_dir,
                "decode_omc": decode_omc,
                "dflash2_omc": f"{omc_dir}/dec70_df2_5l.omc",
                "ar_s1_omc": f"{omc_dir}/dec70_ar_s1.omc",
                "pf70_hc_ap_omc": prefill_omc,
                "pf70_gdn_ao_omc": f"{omc_dir}/pf70_gdn_ao.omc",
                "pf70_qsa_ao_omc": f"{omc_dir}/pf70_qsa_ao.omc",
                "pf70_ffn_moe_omc": f"{omc_dir}/pf70_ffn_moe.omc",
                "pf70_df2_ctx_omc": f"{omc_dir}/pf70_df2_ctx.omc",
                "pf70_outhc_lm_omc": f"{omc_dir}/pf70_outhc_lm.omc",
                "dflash2_weight_dir": df2_dir,
                "sparse_indexer_path": f"{weight_subdir}/ar_sparse_indexer.bin",
                "enable_kv4_256k": args.ctx != "16k",
                "enable_freelong": True,
                "enable_ngram_prematch": True,
                "freelong_refresh": 4,
                "offload_slots": args.offload_slots,
                "cpu_moe_pct": (
                    45 if args.mode in ("tap_lowio_v2_aw4", "w3_g128") else 0
                ),
                "cpu_moe_workers": 8,
                "macro_cap": 4096,
                "enable_layer_major2": True,
            },
        },
        "tokenizer_config": {
            "tokenizer_file": f"{root}/tokenizer.json",
            "eos_token_id": 248046,
            "bos_token_id": -1,
            "pad_token_id": 248044,
            "add_bos": False,
            "add_eos": False,
            "special_tokens": {
                "<|endoftext|>": 248044,
                "<|im_start|>": 248045,
                "<|im_end|>": 248046,
            },
        },
    }

    testcase_json = {
        "tokenizer_type": "Qwen",
        "tokenizer_path": f"{root}/tokenizer.json",
        "model_path_prefill": prefill_omc,
        "model_path_decode": decode_omc,
        "model_meta_config": f"{root}/model.json",
        "model_weight_dir_prefill": weight_subdir,
        "model_weight_dir_decode": weight_subdir,
        "sentences": [
            {
                "prompt": "The capital of France is",
                "seed": 99,
                "topK": 1,
                "topP": 1.0,
                "temperature": 1.0,
                "maxGenTokens": 128,
                "repetitionPenalty": 1.0,
                "stopSeq": ["<|endoftext|>", "<|im_end|>"],
            }
        ],
    }

    (out_dir / "model.json").write_text(
        json.dumps(model_json, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "testcase.json").write_text(
        json.dumps(testcase_json, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported tokenizer.json (sha256={sha256_file(dst_tok)})")
    print(f"Exported {out_dir / 'model.json'} and {out_dir / 'testcase.json'}")


if __name__ == "__main__":
    main()
