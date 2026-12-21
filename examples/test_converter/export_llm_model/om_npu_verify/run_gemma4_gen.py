#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""ACL python 运行 prefill.om + decode.om 生成文本 (gemma4-E2B)。

prefill OM (seq=64) 处理 prompt → logits + kv;
decode OM (seq=1) 逐 token 生成。
关键: 用 wrapper.get_sample_inputs 的 mask/kv 约定 (gemma4 shared KV 要求 pad 位
不被 all-mask,否则污染 store 层 KV → 共享层输出错误) + 覆盖 embeddings/PLE/output_pos。

用法:
  source scripts/cann_lm_compile/set_env_cann.sh --npu   # ③ NPU verify-runtime
  cd examples/test_converter/export_llm_model/om_npu_verify
  HF=<hf_model_dir> $DOPT_PYTHON run_gemma4_gen.py "The capital of China is"

OM 产物路径 (prefill.om + decode.om) 在本脚本 PREFILL_OM / DECODE_OM 常量里配置。
当前指向 /tmp/opencode/gemma4_pd/ (converter --mode prefill-decode 导出 + C++ 编译产物)。
"""

import os
import sys
import json
import dataclasses
import torch

PREFILL_OM = os.environ.get("PREFILL_OM", "/tmp/opencode/gemma4_pd/prefill.om")
DECODE_OM = os.environ.get("DECODE_OM", "/tmp/opencode/gemma4_pd/decode.om")
E2B = os.environ["HF"]
KV_MAX = int(os.environ.get("KV_MAX", "2048"))
MAX_NEW = int(os.environ.get("MAX_NEW", 30))
PREFILL_SEQ = int(os.environ.get("PREFILL_SEQ", 64))
DEV = int(os.environ.get("DEVICE_ID", "0"))
NUM_LAYERS = int(os.environ.get("NUM_LAYERS", "0"))

import torch_npu  # noqa: F401  # for wrapper eager if needed; mainly for mask helpers
from host_embeddings import load_quant_embeddings

# cann_local_lm fused_ops 为无 torch_npu 环境构建 (register_fake npu:: 假算子); ③ 有真 torch_npu 时
# 这些 op 已由 torch_npu 注册 Meta → cann_local_lm 再 register_fake 冲突. 包一层跳过已注册的 op,
# 用 torch_npu 的 (等价 _HAS_TORCH_NPU=True), 避免改 cann_local_lm/_library.py.
_rf = torch.library.register_fake


def _safe_register_fake(*a, **k):
    _deco = _rf(*a, **k)

    def _wrap(fn):
        try:
            return _deco(fn)
        except RuntimeError:
            return fn

    return _wrap


torch.library.register_fake = _safe_register_fake
try:
    from cann_local_lm.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig
    from cann_local_lm.models.gemma4.modeling_gemma4 import load_gemma4_weights
    from cann_local_lm.models.gemma4.export_wrapper import Gemma4ExportWrapper
finally:
    torch.library.register_fake = _rf

from transformers import AutoTokenizer

DT = torch.bfloat16
runner_pf = None
runner_dc = None

# --- load model + wrapper (CPU, for mask helpers + kv structure) ---
print("[0] Load E2B model + wrapper (CPU)")
with open(f"{E2B}/config.json") as f:
    hf_cfg = json.load(f)
valid = {f.name for f in dataclasses.fields(Gemma4TextConfig)}
cfg = Gemma4TextConfig(
    **{k: v for k, v in hf_cfg.get("text_config", hf_cfg).items() if k in valid}
)
cfg.__post_init__()
model = Gemma4ForCausalLM(cfg).to(dtype=DT).eval()
model = load_gemma4_weights(model, E2B, device="cpu", dtype=DT)
if NUM_LAYERS:
    # 切到与 OM 相同的层数: KV/PLE 形状要跟导出的图一致。
    model.model.layers = model.model.layers[:NUM_LAYERS]
    print(f"  [truncate] layers -> {len(model.model.layers)} (NUM_LAYERS={NUM_LAYERS})")
wrapper = Gemma4ExportWrapper(model, kv_cache_max_len=KV_MAX, batch=1).eval()
HID = cfg.hidden_size
N_LAY = NUM_LAYERS or cfg.num_hidden_layers
PLE_H = cfg.hidden_size_per_layer_input
print(f"  layers={N_LAY}, hidden={HID}")

EMBED = "model.model.embed_tokens"
PLE = "model.model.embed_tokens_per_layer"
quant_tables = load_quant_embeddings(os.environ.get("HOST_WEIGHTS_INFO"), (EMBED, PLE))


def load_eos_ids(tokenizer_eos):
    ids = {1}  # Gemma <eos>
    sources = [tokenizer_eos]
    cfg_path = os.path.join(E2B, "generation_config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            sources.append(json.load(f).get("eos_token_id"))
    for value in sources:
        if isinstance(value, (list, tuple)):
            ids.update(value)
        elif value is not None:
            ids.add(value)
    return ids


tok = AutoTokenizer.from_pretrained(E2B)
EOS_IDS = load_eos_ids(tok.eos_token_id)
print(f"[eos] stop ids: {sorted(EOS_IDS)}")

# --- ACL helpers ---
import acl

OK = 0
H2D = 1
D2H = 2


def ck(n, r):
    if r != OK:
        raise RuntimeError(f"{n} ret={r}")


def tb(t):
    t = t.cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy().tobytes()
    return t.numpy().tobytes()


# ACL reports FP16 and BF16 as distinct types with the same byte width.
_ACL_DT_TO_TORCH = {
    0: torch.float32,
    1: torch.float16,
    2: torch.int8,
    3: torch.int32,
    6: torch.int16,
    9: torch.int64,
    12: torch.bool,
    27: torch.bfloat16,
}


class OMRunner:
    def __init__(self, om_path):
        self.mid, ret = acl.mdl.load_from_file(om_path)
        ck("load", ret)
        self.desc = acl.mdl.create_desc()
        ck("desc", acl.mdl.get_desc(self.desc, self.mid))
        self.ni = acl.mdl.get_num_inputs(self.desc)
        self.no = acl.mdl.get_num_outputs(self.desc)
        self.in_names = [
            acl.mdl.get_input_name_by_index(self.desc, i) for i in range(self.ni)
        ]
        self.in_shapes = []
        self.in_dtypes = []
        for i in range(self.ni):
            d, _ = acl.mdl.get_input_dims(self.desc, i)
            self.in_shapes.append(tuple(d["dims"][: d["dimCount"]]))
            self.in_dtypes.append(
                _ACL_DT_TO_TORCH.get(acl.mdl.get_input_data_type(self.desc, i))
            )
        self.out_shapes = []
        self.out_dtypes = []
        for i in range(self.no):
            d, _ = acl.mdl.get_output_dims(self.desc, i)
            self.out_shapes.append(tuple(d["dims"][: d["dimCount"]]))
            self.out_dtypes.append(
                _ACL_DT_TO_TORCH.get(acl.mdl.get_output_data_type(self.desc, i))
            )
        self.in_ds = acl.mdl.create_dataset()
        self.in_bufs = []
        self.in_refs = []
        for i in range(self.ni):
            sz = acl.mdl.get_input_size_by_index(self.desc, i)
            buf, r = acl.rt.malloc(sz, 2)
            ck("malloc in", r)
            ref = acl.create_data_buffer(buf, sz)
            acl.mdl.add_dataset_buffer(self.in_ds, ref)
            self.in_refs.append(ref)
            self.in_bufs.append((buf, sz))
        self.out_ds = acl.mdl.create_dataset()
        self.out_bufs = []
        self.out_refs = []
        for i in range(self.no):
            sz = acl.mdl.get_output_size_by_index(self.desc, i)
            buf, r = acl.rt.malloc(sz, 2)
            ck("malloc out", r)
            ref = acl.create_data_buffer(buf, sz)
            acl.mdl.add_dataset_buffer(self.out_ds, ref)
            self.out_refs.append(ref)
            self.out_bufs.append((buf, sz))

    def destroy(self):
        """Release datasets before device memory, then unload the model."""
        for ds in (self.in_ds, self.out_ds):
            acl.mdl.destroy_dataset(ds)
        for ref in self.in_refs + self.out_refs:
            acl.destroy_data_buffer(ref)
        for buf, _ in self.in_bufs + self.out_bufs:
            acl.rt.free(buf)
        acl.mdl.destroy_desc(self.desc)
        acl.mdl.unload(self.mid)

    def run(self, inputs):
        for i, t in enumerate(inputs):
            want = self.in_dtypes[i]
            if t.is_floating_point() and want in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
            ):
                t = t.to(want)
            b = tb(t)
            if len(b) != self.in_bufs[i][1]:
                raise RuntimeError(
                    f"input {i} ({self.in_names[i]}): fed {len(b)} B ({t.dtype}), "
                    f"OM expects {self.in_bufs[i][1]} B (dtype={want})"
                )
            ck(
                "memcpy",
                acl.rt.memcpy(
                    self.in_bufs[i][0],
                    self.in_bufs[i][1],
                    acl.util.bytes_to_ptr(b),
                    len(b),
                    H2D,
                ),
            )
        ck("execute", acl.mdl.execute(self.mid, self.in_ds, self.out_ds))
        outs = []
        for i, (buf, sz) in enumerate(self.out_bufs):
            hb, _ = acl.rt.malloc_host(sz)
            ck("memcpy out", acl.rt.memcpy(hb, sz, buf, sz, D2H))
            ob = acl.util.ptr_to_bytes(hb, sz)
            acl.rt.free_host(hb)
            dtype = self.out_dtypes[i] or torch.bfloat16
            outs.append(torch.frombuffer(ob, dtype=dtype).reshape(self.out_shapes[i]))
        return outs


def host_lookup(input_ids, name):
    if name in quant_tables:
        weight, scales = quant_tables[name]
        values, scale = weight[input_ids], scales[input_ids]
    else:
        table = (
            model.model.embed_tokens
            if name == EMBED
            else model.model.embed_tokens_per_layer
        )
        values = table.weight[input_ids].detach()
        scale = torch.ones(input_ids.shape, dtype=DT)
    if name == PLE:
        values = values.reshape(*input_ids.shape, -1, PLE_H)
    return values, scale


def build_inputs(runner, token_ids, start_pos, real_len, kv):
    seq_len = token_ids.shape[1]
    positions = torch.arange(start_pos, start_pos + seq_len, dtype=torch.int32)
    # Prefill and decode share the same sliding KV buffer.
    ring_size = (
        wrapper._sliding_window + PREFILL_SEQ if wrapper._sliding_window else KV_MAX
    )
    if kv is None:
        sample = wrapper.get_sample_inputs(
            seq_len=PREFILL_SEQ, use_embeddings=True, prefill_seq=PREFILL_SEQ
        )
        kv = [tensor for pair in sample[4] for tensor in pair]

    emb, emb_scale = host_lookup(token_ids, EMBED)
    ple, ple_scale = host_lookup(token_ids, PLE)
    by_name = {
        "mask_full": wrapper._build_mask_full(seq_len, KV_MAX, DT, positions),
        "mask_sliding": wrapper._build_mask_sliding(seq_len, ring_size, DT, positions),
        "position_ids": positions.unsqueeze(0),
        "new_kv_cache_pos": positions,
        "sliding_kv_pos": positions % ring_size,
        "output_pos": torch.tensor([real_len - 1], dtype=torch.int32),
        "embeddings": emb,
        "embeddings_scale": emb_scale,
        "per_layer_token_identity": ple,
        "per_layer_token_identity_scale": ple_scale,
    }
    inputs = []
    for name in runner.in_names:
        if name.startswith("past_key_values_"):
            _, layer, slot = name.rsplit("_", 2)
            inputs.append(kv[2 * int(layer) + int(slot)])
        else:
            inputs.append(by_name[name])
    return inputs


def build_prefill(chunk_ids, chunk_real_len, start_pos, kv_prev):
    if runner_pf is None:
        raise RuntimeError("prefill OM has not been loaded")
    return build_inputs(runner_pf, chunk_ids, start_pos, chunk_real_len, kv_prev)


def build_decode(next_token, cached_len, kv_prev):
    if runner_dc is None:
        raise RuntimeError("decode OM has not been loaded")
    return build_inputs(runner_dc, next_token, cached_len, 1, kv_prev)


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Hello, my name is"
    messages = [{"role": "user", "content": prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    all_ids = tok(text, return_tensors="pt")["input_ids"][0]  # [real_len]
    real_len = len(all_ids)
    if real_len > KV_MAX:
        print(f"[WARN] prompt {real_len} > KV_MAX {KV_MAX}, truncating")
        all_ids = all_ids[:KV_MAX]
        real_len = KV_MAX
    print(f"prompt: {prompt!r}  real_tokens={real_len}")

    print("\n[1/3] init ACL + load prefill.om + decode.om")
    r = acl.init()
    if r not in (0, 100002):
        ck("acl.init", r)
    ck("set_device", acl.rt.set_device(DEV))
    global runner_pf, runner_dc
    runner_pf = OMRunner(PREFILL_OM)
    runner_dc = OMRunner(DECODE_OM)
    print(f"  prefill: {runner_pf.ni} in / {runner_pf.no} out")
    print(f"  decode:  {runner_dc.ni} in / {runner_dc.no} out")

    # chunked prefill: 按 PREFILL_SEQ 切块, 逐块跑 prefill OM, KV 累积传递
    num_chunks = (real_len + PREFILL_SEQ - 1) // PREFILL_SEQ
    print(f"\n[2/3] prefill ({num_chunks} chunk(s), seq={PREFILL_SEQ})")
    kv_prev = None
    logits = None
    for ci in range(num_chunks):
        start = ci * PREFILL_SEQ
        end = min(start + PREFILL_SEQ, real_len)
        clen = end - start
        chunk_ids = all_ids[start:end]
        if clen < PREFILL_SEQ:
            chunk_ids = torch.cat(
                [
                    chunk_ids,
                    torch.full(
                        (PREFILL_SEQ - clen,), tok.pad_token_id, dtype=torch.long
                    ),
                ]
            )
        chunk_ids = chunk_ids.unsqueeze(0)  # [1, PREFILL_SEQ]
        pf_inputs = build_prefill(chunk_ids, clen, start, kv_prev)
        pf_outs = runner_pf.run(pf_inputs)
        logits = pf_outs[0]
        kv_prev = pf_outs[1:]
        print(f"  chunk {ci}: tokens [{start}:{end}] (real={clen}) → ok")
    next_tok = logits[0, 0].argmax().item()
    tokens = [next_tok]
    print(f"  prefill → tok={next_tok} ({tok.decode([next_tok])!r})")
    print(f"  logits top5: {torch.topk(logits[0, 0].float(), 5).indices.tolist()}")

    print(f"\n[3/3] decode loop ({MAX_NEW} steps)")
    cached_len = real_len
    for step in range(1, MAX_NEW):
        if next_tok in EOS_IDS:
            break
        nt = torch.tensor([[next_tok]], dtype=torch.int64)
        dc_inputs = build_decode(nt, cached_len, kv_prev)
        dc_outs = runner_dc.run(dc_inputs)
        logits = dc_outs[0]
        kv_prev = dc_outs[1:]
        cached_len += 1
        next_tok = logits[0, 0].argmax().item()
        tokens.append(next_tok)
        text = tok.decode(tokens, skip_special_tokens=True)
        print(
            f"  step {step}: tok={next_tok} ({tok.decode([next_tok])!r})  | text: {text!r}"
        )
        if next_tok in EOS_IDS:
            print(f"  (EOS: tok {next_tok})")
            break

    full = tok.decode(tokens, skip_special_tokens=True)
    stopped = tokens[-1] in EOS_IDS
    print(
        f"\n{'=' * 60}\nPrompt: {prompt!r}\nGenerated: {full!r}\n"
        f"tokens={len(tokens)} stopped_on_eos={stopped} "
        f"(eos set={sorted(EOS_IDS)})\n{'=' * 60}"
    )
    runner_pf.destroy()
    runner_dc.destroy()


if __name__ == "__main__":
    main()
    # 结果已全部输出，直接退出。
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
