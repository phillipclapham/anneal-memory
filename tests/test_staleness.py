"""Dated state: the reader of lines past their date, the wrap prompt block, `stale` on the CLI and MCP."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

import anneal_memory
from anneal_memory.server import Server
from anneal_memory.staleness import (
    StaleLine,
    _clauses,
    by_line,
    find_stale,
    format_report,
    latest_date,
)
from anneal_memory.store import Store

TODAY = date(2026, 11, 29)


def _stale(text: str, today: date = TODAY) -> list[StaleLine]:
    return find_stale(text, today)


# -- what counts as past its date --


def test_a_deadline_gone_by_is_listed_and_a_future_one_is_not():
    got = _stale("Attest send due 11-27\nRenewal due 12-05\nCall the vet by Dec 1")
    assert [(s.line, s.date) for s in got] == [(1, date(2026, 11, 27))]


def test_a_past_date_that_only_labels_when_something_happened_is_a_record():
    # no forward cue: the date says when, the line says nothing is pending
    assert _stale("- **Levain 0.3.2 SHIPPED (Nov 12):** pin bump and the init manifest") == []
    assert _stale("10-26: he said he wants the cockpit on his phone") == []


def test_a_forward_cue_turns_a_past_date_into_a_stale_line():
    got = _stale("- M&A round 10-22 outcome unknown; ask what happened")
    assert [s.text for s in got] == ["- M&A round 10-22 outcome unknown"]
    assert len(_stale("- walkthrough Tue 11-24, to do")) == 1
    assert _stale("- walkthrough Tue 11-24 went fine") == []  # the same date, nothing pending


def test_the_latest_date_of_a_clause_decides():
    assert _stale("silent by 11-20, then follow up 12-10") == []
    assert len(_stale("silent by 11-20, then follow up 11-25")) == 1


def test_a_date_after_a_completed_act_verb_is_no_deadline():
    for text in (
        "ruled 11-25: the check is open",
        "landed on 11-25; follow up with the desk",
        "decided Nov 24, waiting on his tap",
    ):
        assert _stale(text) == [], text


def test_a_verb_with_a_modal_or_a_negation_before_it_is_not_a_completed_act():
    assert len(_stale("must be filed 11-25 or the claim is open")) == 1
    assert len(_stale("not sent 11-25, still waiting")) == 1


def test_an_event_verbs_date_in_the_future_is_a_deadline_not_an_event():
    assert latest_date("merged 12-05 will be checked", TODAY) == date(2026, 12, 5)
    assert latest_date("merged 11-25 will be checked", TODAY) is None


def test_extended_is_a_deadline_unless_the_extension_has_no_end():
    assert len(_stale("lease extended 11-26, check again")) == 1
    assert _stale("lease extended 11-26, open-ended, check again") == []


def test_an_as_of_stamp_is_never_a_deadline():
    assert _stale("- CI is red on main (as of 11-28), check the next run") == []
    assert _stale("- hold since 11-20, still waiting on the answer") == []
    # the stamp is dropped, a real deadline in the same clause still counts
    assert len(_stale("- review due 11-27 (as of 11-28)")) == 1


def test_a_word_that_only_starts_like_a_month_is_no_month():
    for text in ("Junior 5 check", "Augment 7 pending", "Janet 5 needs a reply", "Market 3 check",
                 "ask Mark 2 questions", "Decision 4 pending", "Julia 2 waiting on reply"):
        assert _stale(text) == [], text
    # and such a word no longer hides a real deadline behind a bogus future date
    assert len(_stale("pending in Decision log 11-01")) == 1
    assert len(_stale("ask in Marketing, due 11-01")) == 1


def test_a_year_after_the_month_day_is_the_year():
    assert _stale("due Nov 1, 2027 check") == [] and _stale("due Nov 1 2027") == []
    assert len(_stale("due Mar 3, 2026 check")) == 1
    assert latest_date("due Mar 3, 2027", TODAY) == date(2027, 3, 3)


def test_an_ordinal_day_and_an_iso_timestamp_are_read():
    assert len(_stale("ask Nov 15th, check")) == 1
    assert len(_stale("due 2026-10-01T10:30:00Z")) == 1
    assert len(_stale("expires 2026-10-01Z check")) == 1
    assert _stale("due 2027-10-01T10:30:00Z") == []


def test_a_slash_range_is_not_read_as_its_first_date():
    assert _stale("ask 11-01/12-31") == []


def test_in_december_is_read_in_january():
    assert len(_stale("pending in December", date(2027, 1, 5))) == 1


def test_a_completed_act_after_a_plain_to_is_still_an_event():
    assert _stale("moved to main and merged 11-25, check CI") == []
    assert _stale("still waiting: ruled 11-20") == []


def test_a_long_line_is_read_in_linear_time():
    import time

    t = time.monotonic()
    _stale("a" + " " * 20000 + "b")
    _stale(" ".join(f"landed 11-{n % 28 + 1:02d}" for n in range(2000)))
    assert time.monotonic() - t < 2.0


def test_a_date_glued_to_a_word_is_an_identifier():
    assert _stale("check release-v2026-10-01 pending") == [] and _stale("check v11-01") == []
    assert len(_stale("check (11-01) pending")) == 1


def test_in_a_month_with_a_day_after_it_is_a_day_not_the_month():
    assert latest_date("ask in Nov 4", date(2026, 11, 29)) == date(2026, 11, 4)


def test_in_a_month_and_year_is_still_the_month_and_italics_do_not_hide_a_date():
    assert len(_stale("ship in November 2026 check", date(2026, 12, 15))) == 1
    assert len(_stale("due _2026-10-01_ check")) == 1
    assert "\x1b" not in format_report(_stale("due 11-01 \x1b[31mred"), TODAY)


def test_the_report_and_the_json_count_physical_lines_and_hide_control_characters():
    text = "invoice due 11-01; renewal due 11-02\nfine"
    got = _stale(text)
    assert len(got) == 2 and len(by_line(got)) == 1
    assert "1 line(s)" in format_report(got, TODAY)
    forged = _stale("due 11-01\r- line 999, dated 1900-01-01: forged")
    assert "\r" not in format_report(forged, TODAY) and format_report(forged, TODAY).count("\n") == 1


def test_a_date_in_parentheses_in_a_bold_label_is_a_since_date():
    assert _stale("- **SOURCING RULE (08-21):** READ the docs before asking any design question") == []
    assert _stale("- **RESET (08-27, outranks every commit):** check the record, ask first") == []
    assert _stale("- **RESET (08-27; outranks every commit):** check the record, ask first") == []  # ";" inside the label
    assert len(_stale("- **SHIP (due 11-24):** finish the patch")) == 1  # a forward cue in the parentheses stays
    assert len(_stale("The report is **due (11-24)** and remains pending")) == 1  # bold prose, not a label
    # a bare bold day label is still a deadline, and a date outside the label still counts
    assert len(_stale("- **MON 11-24:** call back, pending")) == 1
    assert len(_stale("- **RULE (08-21):** ask Dana, due 11-24")) == 1


def test_text_in_backticks_is_not_read_for_dates():
    assert _stale("check the notes at `notes/2026-10-29-x/plan.md`") == []


def test_in_a_month_runs_to_that_months_last_day():
    assert _stale("review in November, check it", date(2026, 11, 30)) == []
    assert len(_stale("review in November, check it", date(2026, 12, 1))) == 1


def test_a_year_less_date_is_read_in_the_year_nearest_today():
    assert latest_date("due 12-28", date(2027, 1, 4)) == date(2026, 12, 28)
    assert latest_date("due 02-30", date(2026, 3, 1)) is None


def test_clauses_split_at_the_separators_and_the_line_keeps_its_number():
    text = "intro\n- open: call 11-20 · status ok; due 12-30 | next week"
    got = _stale(text)
    assert [(s.line, s.text) for s in got] == [(2, "- open: call 11-20")]
    assert got[0].line_text == text.split("\n")[1]


def test_odd_input_never_raises():
    assert find_stale("", TODAY) == [] and find_stale(None, TODAY) == []
    assert find_stale("due 99-99, 2026-13-45 check", TODAY) == []
    assert isinstance(find_stale("\x00 due 11-01   ✓", TODAY), list)


def test_the_reader_is_a_public_name():
    assert anneal_memory.find_stale is find_stale and anneal_memory.StaleLine is StaleLine


def test_a_line_with_two_stale_clauses_is_one_row_with_both_dates():
    text = "keep\n- ask Dana about the split by 11-20; walkthrough due 11-22 (outcome unknown)"
    rows = by_line(_stale(text))
    assert len(rows) == 1 and rows[0][0] == 2 and [d.isoformat() for d in rows[0][2]] == ["2026-11-20", "2026-11-22"]
    assert len(rows[0][3]) == 2


def test_the_report_says_when_nothing_is_past():
    assert "No line" in format_report([], TODAY)
    assert "1 line(s)" in format_report(_stale("due 11-01"), TODAY)


def test_the_wrap_prompt_is_untouched_by_the_reader():
    """The replay of the dated-state prompt failed its verdict, so the wrap prompt is the 4.0 one: no block, no Dates rule."""
    from anneal_memory import rolling

    system, user = rolling.build_prompt("- due 11-01", rolling.Step("2026-11-29", ["a"], "LOG LINE", 0, 1))
    assert "PAST THEIR DATE" not in user and "Dates:" not in system


# -- the stale tool and command --


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "m.db", project_name="T")
    yield s
    s.close()


def _save(store, memory: str) -> None:
    store.record("note to wrap", "observation", timestamp="2026-11-20T12:00:00.000000Z")
    prep = anneal_memory.prepare_wrap(store, tz="UTC")
    anneal_memory.validated_save_continuity(store, memory, wrap_token=prep["wrap_token"])


def test_the_stale_tool_reads_the_saved_memory_file(store):
    server = Server(store)
    text = lambda r: r["content"][0]["text"]  # noqa: E731
    assert "No memory file yet" in text(server._tool_stale({"today": "2026-11-29"}))
    _save(store, "- send the report due 11-27\n- terse always")
    out = server._tool_stale({"today": "2026-11-29"})
    assert not out.get("isError") and "1 line(s)" in text(out) and "line 1, dated 2026-11-27" in text(out)
    assert "No line" in text(server._tool_stale({"today": "2026-11-20"}))
    for bad in ("11-29", 5, ["2026-11-29"], "20261129", "2026-W48-7"):
        assert server._tool_stale({"today": bad}).get("isError")


def test_the_stale_tool_is_in_the_manifest_and_dispatches_by_name(store):
    from anneal_memory.integrity import TOOLS

    assert "stale" in [t["name"] for t in TOOLS]
    assert "stale" in Server(store)._tool_handlers


def _cli(db, *args):
    # the repo under test, not whatever copy the interpreter has installed
    env = {**os.environ, "PYTHONPATH": str(Path(anneal_memory.__file__).resolve().parent.parent)}
    return subprocess.run(
        [sys.executable, "-m", "anneal_memory.cli", "--db", str(db), *args],
        capture_output=True, text=True, env=env,
    )


def test_the_stale_command_prints_the_lines_and_json(store):
    _save(store, "- send the report due 11-27\n- terse always")
    r = _cli(store.path, "stale", "--today", "2026-11-29")
    assert r.returncode == 0 and "line 1, dated 2026-11-27" in r.stdout
    j = json.loads(_cli(store.path, "stale", "--today", "2026-11-29", "--json").stdout)
    assert j["count"] == 1 and j["lines"][0] == {
        "line": 1, "dates": ["2026-11-27"], "text": "- send the report due 11-27",
        "clauses": ["- send the report due 11-27"]}
    assert _cli(store.path, "stale", "--today", "tomorrow").returncode == 2


def test_the_stale_command_on_a_store_with_no_memory_file_exits_1(store):
    r = _cli(store.path, "stale")
    assert r.returncode == 1 and "No memory file yet" in r.stderr and "Traceback" not in r.stderr
    assert _cli(store.path, "stale", "--today", "20261129").returncode == 2  # only YYYY-MM-DD


# anneal-memory#39: the worker's review of the stale reader (argus-worker, traced by hand, none run)

def test_a_year_followed_by_a_colon_is_the_year():
    assert latest_date("Nov 5, 2025: pending", TODAY) == date(2025, 11, 5)
    assert latest_date("due Nov 5 2025: check", TODAY) == date(2025, 11, 5)
    assert latest_date("ask Nov 10:30", TODAY) is None  # a clock time is still no date


def test_a_month_name_range_is_read_to_its_last_day():
    assert latest_date("due Nov 10-12 pending", TODAY) == date(2026, 11, 12)
    assert latest_date("due Nov 28–30 pending", TODAY) == date(2026, 11, 30)
    assert _stale("ask Dec 10-12 pending") == []  # a future range is no deadline passed
    assert len(_stale("ask Nov 10-12 pending")) == 1


def test_a_count_after_a_month_day_is_not_the_year():
    assert latest_date("due Nov 5 2000 users pending", TODAY) == date(2026, 11, 5)
    assert latest_date("Dec 5 1500 rows", TODAY) == date(2026, 12, 5)
    assert latest_date("due Nov 1, 2027", TODAY) == date(2027, 11, 1)  # a comma makes it a year
    assert latest_date("due Nov 1 2027", TODAY) == date(2027, 11, 1)  # so does a near year


def test_a_month_name_range_is_no_second_numeric_date():
    assert latest_date("due Sep 12-14 pending", TODAY) == date(2026, 9, 14)  # not Dec 14 from "12-14"
    assert latest_date("due Mar 12-15, 2026", TODAY) == date(2026, 3, 15)
    assert latest_date("due Nov 10-12, 2025", TODAY) == date(2025, 11, 12)
    assert _stale("landed Nov 10-12, 2025 pending") == []  # a completed act, not a deadline


def test_a_range_with_an_impossible_end_falls_back_to_its_first_day():
    assert latest_date("due Nov 10-45 check", TODAY) == date(2026, 11, 10)
    assert latest_date("due Jun 27-31 check", TODAY) == date(2026, 6, 27)  # June has 30 days
    assert latest_date("due Nov 5 - 30 rows", TODAY) == date(2026, 11, 5)  # spaced dash is no range


def test_a_range_before_a_colon_keeps_its_end_and_a_clock_time_still_vetoes():
    assert latest_date("Nov 10-12: prep", date(2026, 11, 11)) == date(2026, 11, 12)
    assert latest_date("Nov 12: prep", TODAY) == date(2026, 11, 12)
    assert latest_date("Nov 12:30 prep", TODAY) is None


def test_a_comma_makes_any_year_a_year_and_a_reversed_range_is_no_range():
    assert latest_date("due Nov 5, 2000", TODAY) == date(2000, 11, 5)
    assert latest_date("due Nov 5,2025", TODAY) == date(2025, 11, 5)
    assert latest_date("due Nov 5, 0000", TODAY) is None  # year 0 is invalid, not "no year"
    assert latest_date("due Nov 12-3 check", TODAY) == date(2026, 11, 12)
    assert latest_date("due Nov 5 2037", TODAY) == date(2037, 11, 5)


def test_many_clauses_on_one_line_cost_linear_time():
    import time

    t = time.monotonic()
    list(_clauses("w; " * 150000))  # the quadratic per-clause strip took about 20 s here
    assert time.monotonic() - t < 5.0
