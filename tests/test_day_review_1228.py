"""Day-close review 12-28: stored times every reader takes the same way."""
import argparse
from datetime import timezone

from anneal_memory import rolling
from anneal_memory.cli import _format_timestamp, cmd_stats
from anneal_memory.store import Store


def test_stats_counts_a_time_stored_with_no_zone(tmp_path, capsys):
    db = tmp_path / "m.db"
    with Store(db) as s:
        s._importing = True  # how a finer-than-stored legacy time is kept as given
        s.record("now", "observation")
        s.record("old", "observation", timestamp="2026-12-01T10:00:00.1234567")
    cmd_stats(argparse.Namespace(db=str(db), json=True, project_name=None))
    import json
    ages = json.loads(capsys.readouterr().out)["episodes"]["by_age"]
    assert sum(ages.values()) == 2, ages


def test_a_boundary_time_does_not_crash_the_formatter():
    ts = "9999-12-31T23:59:59-05:00"
    assert _format_timestamp(ts) == ts


def test_a_wrap_orders_finer_digits_as_recall_does():
    rows = [("b", "2026-12-01T12:00:00.123456789Z", "observation", "second"),
            ("a", "2026-12-01T11:00:00z", "observation", "first"),
            ("c", "2026-12-01T14:00:00Z", "observation", "third")]
    [step] = rolling.plan_steps(rows, tz=timezone.utc)
    assert step.episode_ids == ["a", "b", "c"]
