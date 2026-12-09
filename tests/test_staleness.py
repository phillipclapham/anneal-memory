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
    """The replay of the dated-state prompt failed its verdict, so the wrap prompt carries no stale-line block and no Dates rule."""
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


def test_a_long_run_of_extended_dates_reads_in_linear_time():
    import time

    start = time.monotonic()
    find_stale("extended 11-26 " * 1500, TODAY)
    assert time.monotonic() - start < 5  # was 14 s at 17,000 characters


def test_a_future_stamp_a_code_span_separator_and_a_named_year_are_read_as_written():
    assert latest_date("report due 11-15 (as of 11-28), pending", date(2026, 11, 20)) == date(2026, 11, 15)
    assert find_stale("check `foo; due 11-01`", TODAY) == []
    assert latest_date("renewal pending in November 2027", date(2026, 12, 15)) == date(2027, 11, 30)


def test_the_month_may_is_no_modal_and_a_report_row_has_no_c1_or_bidi_controls():
    assert find_stale("**May 3:** landed 11-25, check next", TODAY) == []  # was listed: May read as a modal
    row = format_report(find_stale("due 11-20 \x9b2J‮evil", TODAY), TODAY)
    assert "\x9b" not in row and "‮" not in row


# --- date reader misreads found by hand-tracing (#39), each reproduced on a real line first ---


def test_year_followed_by_colon_is_still_the_year():
    """`Nov 5, 2027: x` read the year as absent, so the date fell in 2026 and the line was listed."""
    assert latest_date("due Nov 5, 2027: ship it", TODAY) == date(2027, 11, 5)
    assert _stale("due Nov 5 2027: ship it") == []


def test_month_day_range_is_read_at_its_end():
    """`Nov 10-12` read as Nov 10 (and its `10-12` as Oct 12): a range still open on day 11 was past."""
    assert latest_date("due Nov 10-12", date(2026, 11, 11)) == date(2026, 11, 12)
    assert find_stale("due Nov 10-12", date(2026, 11, 11)) == []


def test_count_range_before_a_unit_noun_is_not_a_date():
    """`10-12 people` read as Oct 12."""
    assert latest_date("waiting on 10-12 people to reply", TODAY) is None
    assert latest_date("waiting on 10-12", TODAY) == date(2026, 10, 12)  # bare, it is still a date


def test_a_count_after_month_day_is_not_a_year():
    """`Dec 20 1500 words` read the count as year 1500."""
    assert latest_date("due Dec 20 1500 words", TODAY) == date(2026, 12, 20)
    assert latest_date("due Dec 20, 2027", TODAY) == date(2027, 12, 20)


def test_unclosed_parens_in_a_bold_label_stay_linear():
    """Each unclosed `(` rescanned to the line end: 4.6 s at 10k parens, 18 s at 20k."""
    import time

    line = "**" + "(x " * 20000 + ":**"
    start = time.perf_counter()
    find_stale(line, TODAY)
    assert time.perf_counter() - start < 5


def test_review_round_regressions():
    """L1 round: an impossible end day falls back to the start; a real `11-25 item` stays a date;
    short dates beside many month-days stay linear."""
    import time

    assert latest_date("due Nov 29-31", date(2026, 11, 1)) == date(2026, 11, 29)
    assert latest_date("Phill 10-25 item 21: check it", TODAY) == date(2026, 10, 25)
    line = "due " + "Nov 1 11-12 " * 5000
    start = time.perf_counter()
    find_stale(line, TODAY)
    assert time.perf_counter() - start < 5


def test_l3_round_one_range_and_year_shapes():
    t = date(2026, 11, 11)
    assert latest_date("due Nov 10-12: ship", t) == date(2026, 11, 12)  # a colon after a range keeps the range
    assert latest_date("due Nov 10:30", t) is None  # a time is no date
    assert latest_date("due Nov 1 - 5pm", date(2026, 11, 2)) == date(2026, 11, 1)  # a spaced dash is prose
    assert find_stale("landed Nov 9-10, follow up", t) == []  # an event range is stripped whole
    assert find_stale("as of Nov 8-9, still waiting", t) == []
    assert latest_date("due Oct 10, 2019", t) == date(2019, 10, 10)  # a pre-2020 year after a comma is a year
    assert latest_date("due Nov 5, 2027-see note", t) == date(2027, 11, 5)
    assert latest_date("11-05 hours logged", t) == date(2026, 11, 5)  # only an ascending pair is a count
    assert latest_date("due May 0-5 items", t) is None


def test_extended_stays_a_deadline_unless_open_ended_later_in_the_clause():
    assert len(find_stale("extended 11-26, check", date(2026, 12, 1))) == 1
    assert find_stale("extended 11-26 (open-ended), check", date(2026, 12, 1)) == []


def test_l3_round_two_event_year_hyphen_and_padded_month():
    assert find_stale("landed Oct 10, 2025-see note, follow up", date(2026, 12, 1)) == []
    assert latest_date("09-12 hours logged", date(2026, 12, 1)) == date(2026, 9, 12)


# --- attribution parentheses (#40): who ruled when is no deadline ---


@pytest.mark.parametrize("line", [
    "- **Approved work is seated at once and never cut** (Phill 11-29 22:38; 11-30 14:05). Check: launch it, never wait.",
    "- **Before adding a rule ask what he would lose** (see Standing, 11-29). Drop it, do not ask.",
    "He holds the judgement. On day one (11-30) he said he needs work moving; ask before you stall.",
])
def test_an_attribution_parenthesis_is_no_deadline(line):
    assert find_stale(line, date(2026, 12, 1)) == []


@pytest.mark.parametrize("line", [
    "Ship the fix (due 11-24), then check it.",       # a forward cue inside keeps it
    "The report is pending (11-24) and must go out.",  # a bare date with no speech verb after it stays a date
    "Ask about it (Phill 11-24 must confirm).",        # a non-attribution word inside keeps it
])
def test_other_parentheses_stay_dates(line):
    assert len(find_stale(line, date(2026, 12, 1))) == 1


@pytest.mark.parametrize("line", [
    "Invoice due (Phill 11-24).",                          # a deadline word just before keeps it
    "Pending (Phill 11-24 invoice).",                      # a non-attribution word, no cue inside
    "Ship the report (11-24) and asked for sign-off, pending.",  # a bare date, no speaker right after
    "Rollout is pending (Phill said 11-24).",              # `said` inside is what he promised, not when
])
def test_attribution_never_hides_a_real_deadline(line):
    assert len(find_stale(line, date(2026, 12, 1))) == 1


def test_a_bare_date_before_its_speaker_with_a_comma_is_attribution():
    assert find_stale("On day one (11-30), he said it needs work; ask first.", date(2026, 12, 1)) == []


def test_a_bare_date_with_a_speaker_after_it_is_a_deadline_without_an_occasion():
    assert len(find_stale("Pending: go live (11-30), he said.", date(2026, 12, 1))) == 1
    assert len(find_stale("Avoid undue delays on rules (Phill 11-29), wait first.", date(2026, 12, 1))) == 0


# --- day-close review fixes (12-01): shapes that hid a real deadline ---
_T = date(2026, 12, 1)


@pytest.mark.parametrize("line", [
    "Pay the invoice in full (11-24), he said. Pending.",
    "Waiting on the client (11-24), he said.",
    "Deploy at once (11-24), Phill wrote, still pending",
    "Pending: wait in (11-30), he said.",
])
def test_a_preposition_mid_sentence_is_no_occasion_frame(line):
    assert len(find_stale(line, _T)) == 1


@pytest.mark.parametrize("line", [
    "pending: audit due 11-15 year-end close",
    "pending: check 11-24 week of audit",
    "pending: follow up 11-20 hour",
])
def test_a_date_before_a_singular_or_hyphenated_noun_is_a_date(line):
    assert len(find_stale(line, _T)) == 1


def test_a_plural_count_noun_still_makes_a_range_a_count():
    assert find_stale("pending: 10-12 people", _T) == []


def test_a_time_range_is_no_date():
    assert find_stale("Meeting 10-12:30, ask Alice", _T) == []


def test_open_ended_inside_backticks_does_not_close_an_extension():
    assert len(find_stale("lease extended 11-26, marker literally `open-ended`, check again", _T)) == 1


@pytest.mark.parametrize("line", [
    "On billing: waiting on the client (11-24), he said.",
    "lease extended 11-26, marker literally ``open-ended``, check again",
])
def test_round_two_edges_stay_listed(line):
    assert len(find_stale(line, _T)) == 1


def test_a_quoted_bullet_opens_an_occasion_frame():
    assert find_stale("> On day one (11-24), he said it remains pending.", _T) == []


def test_a_code_span_counts_as_one_word_toward_a_negations_reach():
    # "not `x` open-ended" reads exactly as "not x open-ended": the span is one word, so with one word between them the negation reaches the marker and the date stays listed; two words between them are past the reach (the line below is not listed)
    span = find_stale("lease extended 11-26, not `x` open-ended, check", _T)
    plain = find_stale("lease extended 11-26, not x open-ended, check", _T)
    assert [d.date for d in span] == [d.date for d in plain] != []
    assert find_stale("lease extended 11-26, not `temporary` but open-ended, still pending", _T) == []


@pytest.mark.parametrize("sep", ["·", "|"])
def test_an_occasion_frame_does_not_cross_a_clause_separator(sep):
    line = f"On Monday {sep} client still waiting on invoice copy (11-24), he said"
    assert len(find_stale(line, _T)) == 1


@pytest.mark.parametrize("line", [
    "lease extended 11-26, `x`open-ended, still pending",
    "lease extended 11-26, open-ended`x`, still pending",
])
def test_a_marker_touching_a_code_span_still_counts(line):
    assert find_stale(line, _T) == []


def test_a_long_backtick_run_is_linear():
    import time
    t0 = time.monotonic()
    find_stale("lease extended 11-26, " + "`" * 4000 + " open-ended", _T)
    assert time.monotonic() - t0 < 1.0
