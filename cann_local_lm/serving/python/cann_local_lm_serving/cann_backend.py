# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Stage 3 engine adapter: bridges ``EngineBackend`` onto ``cann_local_lm.Engine``."""

from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Mapping, Optional

from .backend import BackendGenerateResult, BackendRequestHandle, TokenCallback
from .service import (
    BadRequestError,
    FinishReason,
    InternalServerError,
    SamplingOptions,
)

logger = logging.getLogger(__name__)


def _read_max_io_tokens(cfg: Mapping[str, Any]) -> Optional[int]:
    cands = [cfg.get("meta_json_path")] + [
        os.path.splitext(p)[0] + ".json"
        for k in ("prefill_omc_path", "decode_omc_path")
        if isinstance(p := cfg.get(k), str) and p
    ]
    for path in dict.fromkeys(p for p in cands if isinstance(p, str) and p):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as fh:
                raw = (json.load(fh).get("model_config") or {}).get("max_io_tokens")
            if raw is None:
                continue
            if not isinstance(raw, bool) and int(raw) > 0:
                return int(raw)
        except Exception as exc:
            logger.warning("Failed to read max_io_tokens from %s (%s)", path, exc)
    return None


def _resolve_model_dir(cfg: Mapping[str, Any]) -> Optional[str]:
    for key in ("tokenizer_path", "meta_json_path", "prefill_omc_path"):
        val = cfg.get(key)
        if isinstance(val, str) and val:
            return val if os.path.isdir(val) else (os.path.dirname(val) or None)
    return None


def _status_of(mod: Any, exc: Exception) -> Any:
    cls = getattr(mod, "CannLmStatusError", None)
    return (
        getattr(exc, "status", None)
        if isinstance(cls, type) and isinstance(exc, cls)
        else None
    )


_CONTEXT_LIMIT_HINTS = ("max_io_tokens", "context", "too long", "capacity")


def _raise_mapped(mod: Any, action: str, exc: Exception) -> None:
    st_enum = getattr(mod, "Status", None)
    if st_enum is not None and _status_of(mod, exc) == st_enum.INVALID_ARGUMENT:
        msg = str(exc).lower()
        code = (
            "context_length_exceeded"
            if any(hint in msg for hint in _CONTEXT_LIMIT_HINTS)
            else None
        )
        raise BadRequestError(f"Engine rejected input: {exc}", code=code) from exc
    raise InternalServerError(f"{action} failed: {exc}") from exc


class _CannRequestHandle:
    """Thread-safe wrapper around ``cann_local_lm.Request``."""

    def __init__(self, request: Any, mod: Any) -> None:
        self._req, self._mod = request, mod
        self._lock, self._closed = threading.Lock(), False

    def cancel(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._req.cancel()
            except Exception as exc:
                if _status_of(self._mod, exc) is None:
                    raise InternalServerError(f"Engine cancel failed: {exc}") from exc

    def wait(self) -> BackendGenerateResult:
        try:
            res = self._req.wait()
        except Exception as exc:
            st_enum = getattr(self._mod, "Status", None)
            if st_enum is not None and _status_of(self._mod, exc) == st_enum.CANCELED:
                return BackendGenerateResult((), "", FinishReason.CANCELLED)
            _raise_mapped(self._mod, "Engine wait", exc)
        finally:
            with self._lock:
                if not self._closed:
                    self._closed = True
                    if callable(close_fn := getattr(self._req, "close", None)):
                        close_fn()

        eng_fr = getattr(self._mod, "FinishReason", None)
        raw_fr = getattr(res, "finish_reason", None)
        if eng_fr is not None and raw_fr == eng_fr.ERROR:
            raise InternalServerError("Engine generation finished with ERROR")
        mapping = (
            {
                eng_fr.MAX_TOKENS: FinishReason.LENGTH,
                eng_fr.STOP_TOKEN: FinishReason.STOP,
                eng_fr.STOP_STRING: FinishReason.STOP,
                eng_fr.CANCELED: FinishReason.CANCELLED,
            }
            if eng_fr is not None
            else {}
        )
        return BackendGenerateResult(
            tuple(int(t) for t in getattr(res, "token_ids", ())),
            str(getattr(res, "text", "")),
            mapping.get(raw_fr, FinishReason.STOP),
        )


class CannLmBackend:
    """``EngineBackend`` adapter over ``cann_local_lm.Engine``."""

    def __init__(
        self,
        engine_cfg: Mapping[str, Any],
        *,
        lib_path: Optional[str] = None,
        engine_module: Any = None,
    ) -> None:
        self._cfg, self._lib_path, self._mod = dict(engine_cfg), lib_path, engine_module
        sents = self._cfg.get("sentences")
        self._defaults: Mapping[str, Any] = (
            sents[0] if isinstance(sents, list) and sents else {}
        )
        self._engine: Any = None
        raw_default_max = self._defaults.get("max_tokens")
        self.default_max_tokens: Optional[int] = (
            int(raw_default_max)
            if isinstance(raw_default_max, int)
            and not isinstance(raw_default_max, bool)
            and raw_default_max > 0
            else None
        )
        self.max_model_len: Optional[int] = _read_max_io_tokens(self._cfg)
        self.model_dir: Optional[str] = _resolve_model_dir(self._cfg)

    def _module(self) -> Any:
        if self._mod is None:
            import cann_local_lm

            self._mod = cann_local_lm
        return self._mod

    def _require_engine(self) -> Any:
        if self._engine is None:
            raise InternalServerError("Engine is not loaded")
        return self._engine

    def count_tokens(self, text: str) -> int:
        tok = self._cfg.get("tokenizer_path")
        if isinstance(tok, str) and tok:
            try:
                from cann_local_lm._token_count import count_tokens as _bpe_count

                return int(_bpe_count(text, tok))
            except Exception:
                pass
        return len(text)

    def load(self) -> None:
        if self._engine is not None:
            return
        mod, c = self._module(), self._cfg
        art = mod.build_model_artifact(
            prefill_omc_path=c.get("prefill_omc_path"),
            decode_omc_path=c.get("decode_omc_path"),
            meta_json_path=c.get("meta_json_path"),
            prefill_weight=c.get("prefill_weight"),
            decode_weight=c.get("decode_weight"),
            is_enable_shared_weight=bool(c.get("is_enable_shared_weight", False)),
        )
        opts = mod.build_engine_options(
            default_chunk_size=1024,
            max_concurrent_prefill=1,
            tokenizer_type=c.get("tokenizer_type"),
            tokenizer_path=c.get("tokenizer_path"),
        )
        self._engine = mod.Engine(artifact=art, options=opts, lib_path=self._lib_path)

    def unload(self) -> None:
        if self._engine is None:
            return
        try:
            self._engine.close()
        finally:
            self._engine = None

    def create_context(self) -> int:
        return int(self._require_engine().create_context().id)

    def set_context(self, ctx_id: int) -> None:
        self._require_engine().set_context(ctx_id)

    def destroy_context(self, ctx_id: int) -> None:
        if self._engine is not None:
            self._engine.destroy_context(ctx_id)

    def generate_async(
        self, prompt: str, sampling: SamplingOptions, on_token: TokenCallback | None
    ) -> BackendRequestHandle:
        eng, mod, d = self._require_engine(), self._module(), self._defaults
        pick = lambda v, k, fb: v if v is not None else d.get(k, fb)  # noqa: E731
        sp = mod.build_sampling_params(
            temperature=pick(sampling.temperature, "temperature", 1.0),
            top_k=d.get("top_k", 0),
            top_p=pick(sampling.top_p, "top_p", 1.0),
            seed=pick(sampling.seed, "seed", 0),
            repetition_penalty=d.get("repetition_penalty", 1.0),
        )
        max_tokens = int(pick(sampling.max_tokens, "max_tokens", 0))
        stops = list(sampling.stop or d.get("stop_strings", ())) or None
        try:
            req = eng.generate_async(
                prompt,
                sampling_params=sp,
                max_tokens=max_tokens,
                stop_strings=stops,
                callback=on_token,
            )
        except Exception as exc:
            _raise_mapped(mod, "generate_async", exc)
        return _CannRequestHandle(req, mod)
