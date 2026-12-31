"""Day-close review of 2026-12-30."""

import pytest

from anneal_memory import EpisodeType, IdempotencyConflictError, Store, prepare_wrap, validated_save_continuity

MEMORY = "# memory\n\n## State\nfine.\n"


def test_a_keyed_retry_after_save_meta_is_refused(tmp_path):
    """It returned the step as ready, and the save of it was then refused."""
    with Store(str(tmp_path / "m.db")) as store:
        store.record("one", EpisodeType.OBSERVATION)
        first = prepare_wrap(store)
        validated_save_continuity(store, MEMORY, wrap_token=first["wrap_token"])
        store.record("two", EpisodeType.OBSERVATION)
        assert prepare_wrap(store, idempotency_key="k")["status"] == "ready"
        assert prepare_wrap(store, idempotency_key="k")["status"] == "ready"
        store.save_meta(store.load_meta())
        with pytest.raises(IdempotencyConflictError) as refused:
            prepare_wrap(store, idempotency_key="k")
        assert refused.value.reason == "sources_moved"
