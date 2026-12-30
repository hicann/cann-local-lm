# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Orchestration tests against FakeEngineBackend: serialization, queue limits, context routing, cancellation, idle unload."""

from __future__ import annotations

import asyncio
import json

import pytest

from fake_engine import FakeEngineBackend
from cann_local_lm_serving.chat_template import render_messages, truncate_messages
from cann_local_lm_serving.config import ServerConfig
from cann_local_lm_serving.runtime import OrchestratedInferenceService
from cann_local_lm_serving.service import (
    BadRequestError,
    ChatCompletionInput,
    ChatMessage,
    FinishReason,
    HealthStatus,
    InternalServerError,
    NotFoundError,
    RateLimitError,
    RequestCancelledError,
    RequestTimeoutError,
    SamplingOptions,
    ServiceUnavailableError,
    TextCompletionInput,
)


def _request(text="hi", session=None):
    return ChatCompletionInput(
        "m", (ChatMessage("user", text),), SamplingOptions(), session_id=session
    )


def _service(backend, **config):
    config.setdefault("keep_alive", 0)
    return OrchestratedInferenceService(backend, ServerConfig(model_name="m", **config))


async def _drain(stream):
    return [delta async for delta in stream]


def test_requests_are_serialized_and_a_full_queue_is_rejected():
    async def main():
        backend = FakeEngineBackend(token_delay=0.05)
        service = _service(backend, max_queue_size=0)
        await service.startup()
        first = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)
        with pytest.raises(RateLimitError):
            await service.chat_complete(_request())
        assert (await first).text == "你好！"
        assert backend.max_active == 1 and len(backend.prompts) == 1
        await service.shutdown(1)

    asyncio.run(main())


def test_waiting_requests_time_out_with_503():
    async def main():
        backend = FakeEngineBackend(prefill_delay=0.2)
        service = _service(backend, queue_timeout=0.05)
        await service.startup()
        first = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)
        with pytest.raises(ServiceUnavailableError):
            await service.chat_complete(_request())
        await first
        await service.shutdown(1)

    asyncio.run(main())


def test_contexts_follow_sessions_and_reuse_by_shared_prefix():
    async def main():
        backend = FakeEngineBackend()
        service = _service(backend, max_contexts=2)
        await service.startup()
        await service.chat_complete(_request("first question", "s1"))
        await service.chat_complete(_request("other topic", "s2"))
        await service.chat_complete(
            _request("first question, again", "s1")
        )  # same session: same context
        assert backend.created == 2 and len(backend.contexts) == 2
        assert (
            await service.chat_complete(_request("first question, again", "s1"))
        ).finish_reason is FinishReason.STOP
        await service.shutdown(1)
        assert not backend.contexts and not backend.loaded

    asyncio.run(main())


def test_without_session_prefix_reuse_wins_over_a_fresh_context():
    async def main():
        backend = FakeEngineBackend()
        service = _service(backend, max_contexts=4)
        await service.startup()
        await service.chat_complete(
            _request("a long document prefix that both turns share: a")
        )
        await service.chat_complete(
            _request("a long document prefix that both turns share: a and more")
        )
        assert backend.created == 1
        await service.shutdown(1)

    asyncio.run(main())


def test_stream_disconnect_cancels_the_engine_and_frees_the_slot():
    async def main():
        backend = FakeEngineBackend(token_delay=0.05)
        service = _service(backend)
        await service.startup()
        stream = await service.chat_stream(_request())
        first = await stream.__anext__()
        assert first.text == "你"
        await stream.aclose()
        assert backend.cancelled == 1 and backend.active == 0
        deltas = await _drain(await service.chat_stream(_request()))
        assert [d.text for d in deltas] == ["你", "好", "！", ""] and deltas[
            -1
        ].finish_reason is FinishReason.STOP
        await service.shutdown(1)

    asyncio.run(main())


def test_request_timeout_cancels_generation():
    async def main():
        backend = FakeEngineBackend(tokens=tuple("慢速生成" * 10), token_delay=0.05)
        service = _service(backend, request_timeout=0.1)
        await service.startup()
        with pytest.raises(RequestTimeoutError):
            await service.chat_complete(_request())
        assert backend.cancelled == 1
        with pytest.raises(RequestTimeoutError):
            await _drain(await service.chat_stream(_request()))
        assert backend.cancelled == 2
        await service.shutdown(1)

    asyncio.run(main())


def test_idle_engine_is_unloaded_and_reloaded_on_demand():
    async def main():
        backend = FakeEngineBackend()
        service = OrchestratedInferenceService(
            backend, ServerConfig(model_name="m", keep_alive=0.1), reap_interval=0.05
        )
        await service.startup()
        await asyncio.sleep(0.3)
        assert (
            await service.health()
        ).status is HealthStatus.UNLOADED and not backend.loaded
        assert (
            await service.chat_complete(_request())
        ).text == "你好！" and backend.loaded
        await service.shutdown(1)

    asyncio.run(main())


def test_shutdown_rejects_new_work_and_load_failure_is_reported():
    async def main():
        with pytest.raises(InternalServerError):
            await _service(FakeEngineBackend(fail_load=True)).startup()
        backend = FakeEngineBackend()
        service = _service(backend)
        await service.startup()
        service.begin_shutdown()
        with pytest.raises(ServiceUnavailableError):
            await service.chat_stream(_request())
        await service.shutdown(1)
        assert not backend.loaded and not backend.contexts

    asyncio.run(main())


def test_shutdown_waits_for_in_flight_work_then_cancels_after_timeout():
    async def run(timeout):
        backend = FakeEngineBackend(token_delay=0.03)
        service = _service(backend)
        await service.startup()
        task = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)
        await service.shutdown(timeout)
        return backend, task

    async def first():
        backend, task = await run(1)
        assert (
            await task
        ).finish_reason is FinishReason.STOP and backend.cancelled == 0

    async def second():
        backend, task = await run(0)
        with pytest.raises(RequestCancelledError):
            await task
        assert backend.cancelled == 1 and not backend.loaded

    asyncio.run(first())
    asyncio.run(second())


def test_unknown_model_is_rejected_before_queueing():
    async def main():
        backend = FakeEngineBackend()
        service = _service(backend)
        await service.startup()
        with pytest.raises(NotFoundError):
            await service.chat_complete(
                ChatCompletionInput(
                    "other", (ChatMessage("user", "hi"),), SamplingOptions()
                )
            )
        with pytest.raises(NotFoundError):
            await service.chat_stream(
                ChatCompletionInput(
                    "other", (ChatMessage("user", "hi"),), SamplingOptions()
                )
            )
        assert backend.prompts == [] and not service._queue.busy
        await service.shutdown(1)

    asyncio.run(main())


def test_closing_a_stream_before_its_first_chunk_releases_the_slot():
    async def main():
        backend = FakeEngineBackend()
        service = _service(backend, max_queue_size=0)
        await service.startup()
        stream = await service.chat_stream(_request())
        await stream.aclose()  # never pulled: the wrapper releases the slot itself
        assert backend.prompts == [] and not service._queue.busy
        assert (await service.chat_complete(_request())).text == "你好！"
        await service.shutdown(1)

    asyncio.run(main())


def test_engine_failure_while_attaching_releases_context_and_slot():
    async def main():
        backend = FakeEngineBackend(fail_set_context=True)
        service = _service(backend)
        await service.startup()
        with pytest.raises(RuntimeError):
            await service.chat_complete(_request())
        assert not service._contexts.busy and not service._queue.busy
        await service.shutdown(1)

    asyncio.run(main())


def test_cancelled_non_stream_generation_is_409_and_leaves_memory_untouched():
    async def main():
        backend = FakeEngineBackend(tokens=tuple("慢速生成" * 5), token_delay=0.03)
        service = _service(backend)
        await service.startup()
        task = asyncio.create_task(service.chat_complete(_request("hello", "s")))
        await asyncio.sleep(0.02)
        for handle in list(service._active):
            handle.cancel()
        with pytest.raises(RequestCancelledError):
            await task
        assert all(
            c.text == "" and not c.busy for c in service._contexts._contexts.values()
        )
        await service.shutdown(1)

    asyncio.run(main())


def test_template_special_tokens_come_from_tokenizer_config(tmp_path):
    pytest.importorskip("jinja2")
    config = tmp_path / "tokenizer_config.json"
    config.write_text(
        json.dumps(
            {
                "bos_token": "<s>",
                "eos_token": "</s>",
                "chat_template": "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
            }
        ),
        encoding="utf-8",
    )
    assert (
        render_messages([ChatMessage("user", "hi")], model_dir=str(tmp_path))
        == "<s>hi</s>"
    )


def test_chat_template_priority_and_fallback(tmp_path):
    pytest.importorskip("jinja2")
    messages = [
        ChatMessage("user", "hi"),
        ChatMessage("assistant", "hello"),
        ChatMessage("user", "bye"),
    ]
    plain = render_messages(messages)
    assert plain == "User: hi\nAssistant: hello\nUser: bye\nAssistant: "
    good = tmp_path / "good.jinja"
    good.write_text(
        "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}",
        encoding="utf-8",
    )
    assert (
        render_messages(messages, template_file=str(good))
        == "<user>hi<assistant>hello<user>bye<assistant>"
    )
    config = tmp_path / "tokenizer_config.json"
    config.write_text(
        json.dumps({"chat_template": "{{ messages | length }}"}), encoding="utf-8"
    )
    assert render_messages(messages, model_dir=str(tmp_path)) == "3"
    config.write_text(json.dumps({"chat_template": "{{ broken["}), encoding="utf-8")
    assert render_messages(messages, model_dir=str(tmp_path)) == plain


def test_slot_is_handed_to_the_waiter_instead_of_a_newcomer():
    async def main():
        backend = FakeEngineBackend(token_delay=0.03)
        service = _service(backend, max_queue_size=1)
        await service.startup()
        first = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)  # second is now queued behind the slot
        await first
        third = asyncio.create_task(
            service.chat_complete(_request())
        )  # must queue behind the handed-over slot
        await asyncio.sleep(0.01)
        assert not third.done() and backend.max_active == 1
        await second
        await third
        assert backend.max_active == 1 and not service._queue.busy
        await service.shutdown(1)

    asyncio.run(main())


def test_idle_engine_is_unloaded_only_once_per_idle_period():
    async def main():
        backend = FakeEngineBackend()
        unloads, original = [], backend.unload
        backend.unload = lambda: (unloads.append(1), original())
        service = OrchestratedInferenceService(
            backend, ServerConfig(model_name="m", keep_alive=0.1), reap_interval=0.05
        )
        await service.startup()
        await asyncio.sleep(0.4)
        assert unloads == [1]
        await service.shutdown(1)

    asyncio.run(main())


def test_shutdown_rejects_queued_requests_but_waits_for_the_running_one():
    async def main():
        backend = FakeEngineBackend(token_delay=0.03)
        active_at_unload, original = [], backend.unload
        backend.unload = lambda: (active_at_unload.append(backend.active), original())
        service = _service(backend)
        await service.startup()
        running = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)
        queued = asyncio.create_task(service.chat_complete(_request()))
        await asyncio.sleep(0.01)
        await service.shutdown(1)
        assert (await running).finish_reason is FinishReason.STOP
        with pytest.raises(ServiceUnavailableError):
            await queued
        assert active_at_unload == [
            0
        ]  # the engine was touched only after the running request finished

    asyncio.run(main())


def test_shutdown_after_an_idle_unload_does_not_unload_twice():
    async def main():
        backend = FakeEngineBackend()
        unloads, original = [], backend.unload
        backend.unload = lambda: (unloads.append(1), original())
        service = OrchestratedInferenceService(
            backend, ServerConfig(model_name="m", keep_alive=0.1), reap_interval=0.05
        )
        await service.startup()
        await asyncio.sleep(0.3)
        await service.shutdown(1)
        assert unloads == [1]

    asyncio.run(main())


def test_truncate_messages_and_overflow_policies():
    history = (
        ChatMessage("system", "S"),
        ChatMessage("user", "turn1 " * 10),
        ChatMessage("assistant", "reply1 " * 10),
        ChatMessage("user", "turn2 " * 10),
        ChatMessage("assistant", "reply2 " * 10),
        ChatMessage("user", "final"),
    )
    assert [m.content for m in truncate_messages(history, 2)] == [
        "S",
        "turn2 " * 10,
        "reply2 " * 10,
        "final",
    ]

    async def main():
        # truncate: keeps system + latest turn, shrinks older turns; tail-truncates raw text
        backend = FakeEngineBackend(max_model_len=80)
        svc = _service(
            backend, context_overflow_policy="truncate", context_keep_turns=3
        )
        await svc.startup()
        assert (await svc.get_model("m")).max_model_len == 80
        out = await svc.chat_complete(
            ChatCompletionInput("m", history, SamplingOptions(max_tokens=10))
        )
        assert out.finish_reason is FinishReason.STOP
        sent = backend.prompts[-1]
        assert (
            "System: S" in sent
            and "final" in sent
            and "turn1" not in sent
            and len(sent) <= 70
        )

        with pytest.raises(BadRequestError) as exc_info:
            await svc.chat_complete(
                ChatCompletionInput(
                    "m", (ChatMessage("user", "hi"),), SamplingOptions(max_tokens=80)
                )
            )
        assert exc_info.value.code == "context_length_exceeded"

        await svc.text_complete(
            TextCompletionInput("m", "0123456789" * 10, SamplingOptions(max_tokens=20))
        )
        assert len(backend.prompts[-1]) == 60 and backend.prompts[-1].endswith(
            "0123456789"
        )
        # When max_tokens is omitted, at least 1 output token is reserved (80 -> 79).
        await svc.text_complete(TextCompletionInput("m", "a" * 80, SamplingOptions()))
        assert len(backend.prompts[-1]) == 79
        await svc.shutdown(1)

        # When backend exposes default_max_tokens, omitted max_tokens reserves that budget.
        backend_def = FakeEngineBackend(max_model_len=80, default_max_tokens=30)
        svc_def = _service(backend_def, context_overflow_policy="truncate")
        await svc_def.startup()
        await svc_def.text_complete(
            TextCompletionInput("m", "b" * 65, SamplingOptions())
        )
        assert len(backend_def.prompts[-1]) == 50
        await svc_def.shutdown(1)

        # error: rejects oversized prompt before opening SSE stream
        backend2 = FakeEngineBackend(max_model_len=80)
        svc2 = _service(backend2, context_overflow_policy="error")
        await svc2.startup()
        with pytest.raises(BadRequestError) as exc_info2:
            await svc2.chat_stream(
                ChatCompletionInput(
                    "m", history, SamplingOptions(max_tokens=10), stream=True
                )
            )
        assert (
            exc_info2.value.code == "context_length_exceeded" and backend2.prompts == []
        )
        await svc2.shutdown(1)

    asyncio.run(main())
