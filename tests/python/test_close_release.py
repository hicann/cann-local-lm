"""Regression tests: a closed Engine must not retain backing storage.

Static contract (audited on master 95d8830, C side):
- c_api.cpp to_cpp_artifact copies *paths* into std::string by value, but
  meta_json/omc ``data`` fields are {ptr, size} views into Python memory.
- Those views are consumed during ExecutorCreate only: ResolveMetaJson copies
  meta_json into a std::vector<char>; ModelExecutor::Load restores the graph
  via a non-owning CreateLocalBuffer (read-only parse). Create returns success
  only after full init, so a live Executor no longer reads the buffers.
- ExecutorDestroy does ``delete executor``; the pipeline destructor sets
  stop_ and joins the worker thread before returning.

So after close() the Python keepalive lists no longer protect anything and
can be dropped. These tests pin that with a metadata-only C ABI double
(the real .so is never loaded); they are NOT native/NPU qualification.
"""

import gc
import types
import weakref

import numpy as np

from cann_local_lm._enums import Status
from cann_local_lm.engine import Engine, build_engine_options, build_model_artifact


def _fake_lib():
    """C ABI double: create succeeds with a non-NULL handle, destroy records."""

    def fake_create(art, opts, out):
        out._obj.value = 0x1000
        return int(Status.SUCCESS)

    destroyed = []
    lib = types.SimpleNamespace(
        CANN_LMEngine_ExecutorCreate=fake_create,
        CANN_LMEngine_ExecutorDestroy=lambda h: destroyed.append(h),
    )
    return lib, destroyed


def _make_engine(monkeypatch, artifact=True, options=True):
    lib, destroyed = _fake_lib()
    monkeypatch.setattr("cann_local_lm.engine.get_library", lambda path=None: lib)
    kwargs = {}
    if artifact:
        art, keep = build_model_artifact(
            prefill_omc_data=b"GRAPH", meta_json_data=b'{"k":1}'
        )
        kwargs["artifact"] = (art, keep)
    if options:
        opts, okeep = build_engine_options(
            default_chunk_size=1024,
            max_concurrent_prefill=1,
            tokenizer_type="BPE",
            tokenizer_path="/tmp/tok.json",
        )
        kwargs["options"] = (opts, okeep)
    return Engine(**kwargs), destroyed


class TestCloseReleasesBackingStorage:
    def test_artifact_backing_released_after_close(self, monkeypatch):
        eng, destroyed = _make_engine(monkeypatch)
        probe = np.zeros(2 * 1024 * 1024, dtype=np.uint8)
        eng._art_keepalive.append(probe)
        ref = weakref.ref(probe)
        del probe
        gc.collect()
        assert ref() is not None, "backing must be retained while the engine is open"
        eng.close()
        gc.collect()
        assert ref() is None, "closed engine still retains artifact backing storage"
        assert destroyed == [0x1000]

    def test_options_backing_released_after_close(self, monkeypatch):
        eng, _ = _make_engine(monkeypatch, artifact=False)
        probe = np.zeros(2 * 1024 * 1024, dtype=np.uint8)
        eng._opts_keepalive.append(probe)
        ref = weakref.ref(probe)
        del probe
        gc.collect()
        assert ref() is not None
        eng.close()
        gc.collect()
        assert ref() is None, "closed engine still retains options backing storage"

    def test_close_releases_shared_keepalive_even_with_external_ref(self, monkeypatch):
        """调用方仍持有 (artifact, keepalive) 元组时，close() 也必须真正释放。

        generate.py:121 / chat.py:192 把 build_model_artifact() 的返回值绑在
        局部变量上，该元组在整个会话期间可达。因此 Engine.close() 里若是
        ``self._art_keepalive = []``（重新绑定），外部 list 仍持有缓冲区；
        只有原地 clear() 才能释放。
        """
        lib, _ = _fake_lib()
        monkeypatch.setattr("cann_local_lm.engine.get_library", lambda path=None: lib)
        art, shared_keep = build_model_artifact(
            prefill_omc_data=b"GRAPH", meta_json_data=b'{"k":1}'
        )
        eng = Engine(artifact=(art, shared_keep))
        probe = np.zeros(2 * 1024 * 1024, dtype=np.uint8)
        shared_keep.append(probe)
        ref = weakref.ref(probe)
        del probe
        gc.collect()
        assert ref() is not None
        eng.close()
        gc.collect()
        assert ref() is None, "external keepalive reference still pins backing storage"
        assert shared_keep == [], "keepalive list must be cleared in place, not rebound"

    def test_close_idempotent_and_double_release_safe(self, monkeypatch):
        eng, destroyed = _make_engine(monkeypatch)
        probe = np.zeros(1024, dtype=np.uint8)
        eng._art_keepalive.append(probe)
        ref = weakref.ref(probe)
        del probe
        eng.close()
        eng.close()  # second close must not re-destroy nor raise
        gc.collect()
        assert ref() is None
        assert destroyed == [0x1000]  # destroyed exactly once
