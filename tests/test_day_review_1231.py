"""Day-close review of 2026-12-31."""

import ast
import asyncio
import contextlib
import re
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from anneal_memory import continuity

from anneal_memory import (EpisodeType, IdempotencyConflictError, Store, prepare_wrap,
                           validated_save_continuity)

DOCS = Path(__file__).resolve().parent.parent / "docs" / "integrations"
MEMORY = "# memory\n\n## State\nfine.\n"


def _hook(guide, cls, method, **env):
    """The guide's own method, run without its framework."""
    for block in re.findall(r"^```python\n(.*?)^```", (DOCS / guide).read_text("utf-8"), re.S | re.M):
        for node in ast.parse(block).body:
            if isinstance(node, ast.ClassDef) and node.name == cls:
                fn = next(f for f in node.body if getattr(f, "name", "") == method)
                holder = ast.ClassDef(name="Holder", bases=[ast.Name("Base", ast.Load())],
                                      keywords=[], body=[fn], decorator_list=[], type_params=[])
                holder = ast.fix_missing_locations(ast.Module([holder], []))
                ns = {"EpisodeType": EpisodeType, **env}
                exec("from __future__ import annotations\n" + ast.unparse(holder), ns)
                return ns["Holder"]
    raise AssertionError(f"{cls}.{method} is not in {guide}")


@pytest.fixture
def store(tmp_path):
    with Store(str(tmp_path / "m.db")) as s:
        yield s


def test_camel_step_with_a_blank_reply(store):
    reply = SimpleNamespace(msgs=[SimpleNamespace(content="  \n")])

    class Base:
        def step(self, message, response_format=None):
            return reply

    agent = _hook("camel-ai.md", "MemoryAgent", "step", Base=Base, BaseMessage=type("BaseMessage", (), {}))()
    agent.memory_store = store
    assert agent.step("hello") is reply


def test_camel_step_with_a_blank_message(store):
    """The prefix made it non-blank, so ``record`` kept a bare ``Input:``."""
    reply = SimpleNamespace(msgs=[SimpleNamespace(content="answer")])

    class Base:
        def step(self, message, response_format=None):
            return reply

    agent = _hook("camel-ai.md", "MemoryAgent", "step", Base=Base, BaseMessage=type("BaseMessage", (), {}))()
    agent.memory_store = store
    assert agent.step(" \n") is reply
    assert [e.content for e in store.recall().episodes] == ["answer"]


def test_llamaindex_span_with_a_blank_tool_output(store):
    class ToolOutput:
        content = "\n"

    handler = _hook("llamaindex.md", "AnnealMemorySpanHandler", "prepare_to_exit_span",
                    Base=object, ToolOutput=ToolOutput, LLM=type("LLM", (), {}), store=store)()
    handler.prepare_to_exit_span("id", None, result=ToolOutput())


def test_dspy_callback_with_a_blank_output(store):
    ns = _defs("dspy.md", ("output_trust", "output_text", "AnnealMemoryCallback"), BaseCallback=object,
               dspy=SimpleNamespace(Example=type("Example", (), {})),
               open_store=lambda: contextlib.nullcontext(store))
    ns["AnnealMemoryCallback"]().on_module_end("id", "")


def test_langgraph_callback_with_a_blank_tool_result(store):
    callback = _hook("langgraph.md", "AnnealMemoryCallback", "on_tool_end", Base=object,
                     Store=lambda *a, **k: contextlib.nullcontext(store))()
    callback.db_path = callback.project_name = "x"
    callback.on_tool_end(SimpleNamespace(content="", text=""), run_id=1)


def test_a_keyed_retry_checks_the_identity_version_of_its_own_wrap(store, monkeypatch):
    """Cancelled and prepared again under the retry, the new wrap's version answered
    for the old one, and the retry returned a step whose save was refused."""
    store.record("one", EpisodeType.OBSERVATION)
    first = prepare_wrap(store)
    validated_save_continuity(store, MEMORY, wrap_token=first["wrap_token"])
    store.record("two", EpisodeType.OBSERVATION)
    token = prepare_wrap(store, idempotency_key="k")["wrap_token"]
    store.save_meta(store.load_meta())
    real, replaced = store.load_continuity, []

    def replace_the_wrap():
        replaced.append(1)
        monkeypatch.setattr(store, "load_continuity", real)
        store.wrap_cancelled(expect_token=token)
        prepare_wrap(store)
        return real()

    monkeypatch.setattr(store, "load_continuity", replace_the_wrap)
    with pytest.raises(IdempotencyConflictError):
        prepare_wrap(store, idempotency_key="k")
    assert replaced


def test_pydantic_ai_response_parts(store):
    """Only text is the agent's own; a native tool's return is relayed, and
    may be a dict or a list (pydantic-ai's ``part_kind`` names)."""
    source = (DOCS / "pydantic-ai.md").read_text("utf-8")
    block = next(b for b in re.findall(r"^```python\n(.*?)^```", source, re.S | re.M)
                 if "def record_response" in b)
    fn = next(n for n in ast.parse(block).body
              if getattr(n, "name", "") == "record_response")
    fn.decorator_list = []
    ns = {"EpisodeType": EpisodeType}
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    parts = [SimpleNamespace(part_kind=kind, content=content) for kind, content in (
        ("thinking", "hmm"), ("builtin-tool-return", {"hits": 1}),
        ("text", " \n"), ("text", "the answer"))]
    ctx = SimpleNamespace(deps=SimpleNamespace(memory=store))
    asyncio.run(ns["record_response"](ctx, request_context=None,
                                      response=SimpleNamespace(parts=parts)))
    episodes = store.recall().episodes
    trust = store.effective_trust_map([e.id for e in episodes])
    got = sorted((e.content, trust.get(e.id, "agent")) for e in episodes)
    assert got == [("the answer", "agent"), ("{'hits': 1}", "tool")]


def test_a_keyed_retry_sees_a_save_meta_made_during_it(store, monkeypatch):
    """The version read with the token missed it, and the retry returned a step
    whose save was refused."""
    store.record("one", EpisodeType.OBSERVATION)
    validated_save_continuity(store, MEMORY, wrap_token=prepare_wrap(store)["wrap_token"])
    store.record("two", EpisodeType.OBSERVATION)
    prepare_wrap(store, idempotency_key="k")
    real = store.load_continuity

    def save_meta_first():
        monkeypatch.setattr(store, "load_continuity", real)
        store.save_meta(store.load_meta())
        return real()

    monkeypatch.setattr(store, "load_continuity", save_meta_first)
    with pytest.raises(IdempotencyConflictError):
        prepare_wrap(store, idempotency_key="k")


@pytest.mark.parametrize("returned", ["", " \n", None, "\n" * 600 + "late"])
def test_pydantic_ai_blank_native_return(store, returned):
    source = (DOCS / "pydantic-ai.md").read_text("utf-8")
    block = next(b for b in re.findall(r"^```python\n(.*?)^```", source, re.S | re.M)
                 if "def record_response" in b)
    fn = next(n for n in ast.parse(block).body
              if getattr(n, "name", "") == "record_response")
    fn.decorator_list = []
    ns = {"EpisodeType": EpisodeType}
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    parts = [SimpleNamespace(part_kind="builtin-tool-return", content=returned),
             SimpleNamespace(part_kind="text", content="\n" * 600 + "answer")]
    ctx = SimpleNamespace(deps=SimpleNamespace(memory=store))
    asyncio.run(ns["record_response"](ctx, request_context=None,
                                      response=SimpleNamespace(parts=parts)))
    got = sorted(e.content for e in store.recall().episodes)
    assert got == sorted(["answer"] + (["late"] if returned and returned.strip() else []))


def test_a_keyed_retry_says_closed_when_the_wrap_ends_during_it(store, monkeypatch):
    """It said the wrap stayed open and advised cancelling."""
    store.record("one", EpisodeType.OBSERVATION)
    token = prepare_wrap(store, idempotency_key="k")["wrap_token"]
    real = store.load_continuity

    def end_the_wrap():
        monkeypatch.setattr(store, "load_continuity", real)
        validated_save_continuity(store, MEMORY, wrap_token=token)
        return real()

    monkeypatch.setattr(store, "load_continuity", end_the_wrap)
    with pytest.raises(IdempotencyConflictError) as caught:
        prepare_wrap(store, idempotency_key="k")
    assert caught.value.reason == "wrap_closed"


def test_a_keyed_retry_says_closed_when_saved_before_its_episodes_are_read(store, monkeypatch):
    store.record("one", EpisodeType.OBSERVATION)
    token = prepare_wrap(store, idempotency_key="k")["wrap_token"]
    real = continuity._window

    def save_first(s):
        monkeypatch.setattr(continuity, "_window", real)
        with Store(str(s.path)) as other:  # the saver is another connection
            validated_save_continuity(other, MEMORY, wrap_token=token)
        return real(s)

    monkeypatch.setattr(continuity, "_window", save_first)
    with pytest.raises(IdempotencyConflictError) as caught:
        prepare_wrap(store, idempotency_key="k")
    assert caught.value.reason == "wrap_closed"


@pytest.mark.parametrize("during", ["load_continuity", "build_prompt"])
def test_a_keyed_retry_does_not_return_an_episode_deleted_during_it(store, monkeypatch, during):
    """anneal-memory#88: the rows were checked before the prompt was rebuilt, so
    the retry returned a deleted episode's text in a step the save then refused."""
    gone = store.record("delete me", EpisodeType.OBSERVATION)
    store.record("keep me", EpisodeType.OBSERVATION)
    prepare_wrap(store, idempotency_key="k")
    target = store if during == "load_continuity" else continuity.rolling
    real = getattr(target, during)

    def delete_first(*args, **kwargs):
        monkeypatch.setattr(target, during, real)
        with Store(str(store.path)) as other:
            assert other.delete(gone.id)
        return real(*args, **kwargs)

    monkeypatch.setattr(target, during, delete_first)
    with pytest.raises(IdempotencyConflictError) as caught:
        prepare_wrap(store, idempotency_key="k")
    assert caught.value.reason == "sources_moved"


def _defs(guide, names, **env):
    """The guide's own top-level definitions, run without its framework."""
    found = [node for block in re.findall(r"^```python\n(.*?)^```", (DOCS / guide).read_text("utf-8"), re.S | re.M)
             for node in ast.parse(block).body
             if getattr(node, "name", "") in names]
    ns = {"EpisodeType": EpisodeType, "threading": threading, **env}
    exec("from __future__ import annotations\n" + ast.unparse(ast.Module(found, [])), ns)
    return ns


def test_dspy_and_langgraph_record_the_text_of_an_output_once(store):
    """anneal-memory#85: DSPy stored a Prediction's repr, twice per
    ChainOfThought, and LangGraph a block list's repr."""
    class Prediction(dict):  # dspy.Prediction: an Example with .items()
        pass

    dspy = SimpleNamespace(Example=Prediction)
    ns = _defs("dspy.md", ("output_trust", "output_text", "AnnealMemoryCallback"),
               dspy=dspy, BaseCallback=object, open_store=lambda: contextlib.nullcontext(store))
    assert ns["output_trust"]({"tool_calls": "submit(what the page said)"}) == "tool"
    callback = ns["AnnealMemoryCallback"]()
    answered = Prediction(reasoning="r" * 600, answer="forty-two")
    judged = Prediction(reasoning="thought", answer=" \n")
    for outputs in (answered, judged, answered, Prediction()):
        callback.on_module_end("id", outputs)
    callback.on_tool_end("id", "  \n")

    ns = _defs("langgraph.md", ("AnnealMemoryCallback",), BaseCallbackHandler=object,
               Store=lambda *a, **k: contextlib.nullcontext(store))
    hook = ns["AnnealMemoryCallback"]("x", "x")
    blocks = [{"type": "text", "text": "from a block"}]
    hook.on_tool_end(SimpleNamespace(content=blocks, text="from a block"), run_id=1)
    hook.on_tool_end(None, run_id=2)
    hook.on_tool_end(SimpleNamespace(content="null"), run_id=3)
    hook.on_tool_end([{"type": "text", "text": " "}], run_id=4)

    got = sorted(e.content for e in store.recall().episodes)
    assert len(got) == 2, got
    assert got[0].startswith("answer: forty-two\nreasoning: rrr"), got
    assert got[1] == "from a block"


def test_a_keyed_retry_refuses_when_an_episodes_trust_is_lowered_during_it(store, monkeypatch):
    """anneal-memory#89: the last look compared the episodes' origin keys only, so
    a trust lowered from another connection while the retry rebuilt its prompt
    left it ready, the episode unmarked as a tool's words."""
    lowered = store.record("the build passed", EpisodeType.OBSERVATION)
    store.record("keep me", EpisodeType.OBSERVATION)
    prepare_wrap(store, idempotency_key="k")
    real = store.load_continuity

    def lower_first():
        monkeypatch.setattr(store, "load_continuity", real)
        with Store(str(store.path)) as other:
            other.set_trust(lowered.id, "tool")
        return real()

    monkeypatch.setattr(store, "load_continuity", lower_first)
    with pytest.raises(IdempotencyConflictError) as caught:
        prepare_wrap(store, idempotency_key="k")
    assert caught.value.reason == "sources_moved"


def test_a_keyed_retry_refuses_when_the_store_starts_pruning_during_it(store, monkeypatch):
    """anneal-memory#89, review: whether the store prunes feeds the answer (recall's
    promise). Another connection pruning an older, wrapped episode while the retry
    rebuilt its prompt left the answer saying nothing was pruned."""
    old = store.record("long ago", EpisodeType.OBSERVATION)
    validated_save_continuity(store, MEMORY, wrap_token=prepare_wrap(store)["wrap_token"])
    with store._conn:
        store._conn.execute(
            "UPDATE episodes SET timestamp = '2020-01-01T00:00:00+00:00' WHERE id = ?",
            (old.id,))
    store.record("keep me", EpisodeType.OBSERVATION)
    prepare_wrap(store, idempotency_key="k")
    real = store._prunes_episodes

    def prune_after():
        monkeypatch.setattr(store, "_prunes_episodes", real)
        answer = real()
        with Store(str(store.path)) as other:
            assert other.prune(older_than_days=1) == 1
        return answer

    monkeypatch.setattr(store, "_prunes_episodes", prune_after)
    with pytest.raises(IdempotencyConflictError) as caught:
        prepare_wrap(store, idempotency_key="k")
    assert caught.value.reason == "sources_moved"
