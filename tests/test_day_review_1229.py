"""Day-close review 12-29: the agent-only mark across a meta save."""
from datetime import timezone

from anneal_memory import Store, prepare_wrap, validated_save_continuity
from anneal_memory.continuity import format_wrap_package_text


def wrap(store):
    step = prepare_wrap(store, tz=timezone.utc)
    assert step["status"] == "ready", step
    validated_save_continuity(store, "# memory\n- kept", wrap_token=step["wrap_token"],
                              )
    return step["step"]


def test_save_meta_keeps_an_agent_only_memory_unmarked(tmp_path):
    with Store(tmp_path / "m.db") as s:
        s.set_consolidate_requires_baton(False)
        s.record("one", "observation")
        wrap(s)
        s.save_meta(s.load_meta())
        s.record("two", "observation")
        assert wrap(s)["sources"] == []


def test_save_meta_does_not_clear_a_relayed_memory(tmp_path):
    with Store(tmp_path / "m.db") as s:
        s.set_consolidate_requires_baton(False)
        s.record("one", "observation", trust="tool")
        wrap(s)
        s.save_meta(s.load_meta())
        s.record("two", "observation")
        assert wrap(s)["sources"] == ["tool"]


def test_the_text_of_a_marked_step_states_the_reply_limit(tmp_path):
    with Store(tmp_path / "m.db") as s:
        s.set_consolidate_requires_baton(False)
        s.record("one", "observation", trust="tool")
        result = prepare_wrap(s, tz=timezone.utc)
        step = result["step"]
        head = format_wrap_package_text(result).partition("=== SYSTEM ===")[0]
        assert f"Your reply may take {step['prose_max_chars']:,} of them" in head


def test_the_text_of_an_agent_only_step_states_one_limit(tmp_path):
    with Store(tmp_path / "m.db") as s:
        s.set_consolidate_requires_baton(False)
        s.record("one", "observation")
        text = format_wrap_package_text(prepare_wrap(s, tz=timezone.utc))
        assert "Memory limit: 26,000 characters.\n" in text
