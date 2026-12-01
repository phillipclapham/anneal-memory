"""Dated state: which lines of a memory file are past their date.

A memory file is read as fact at the start of every session. A line that names a
date goes stale on that date ("silent by Tue 11-03", "cap back to 30 on 11-29") and
keeps loading as fact until a rewrite happens to drop it. This module finds those
lines, with no model call and no dependency, so an operator or a host can read them
(``anneal-memory stale``, the ``stale`` MCP tool, ``find_stale``). The wrap prompt does
not use it: a replay of a prompt that listed these lines to the model did not beat the
4.0 prompt (see the CHANGELOG), so the measured wrap prompt is unchanged.

The reader is deliberately small and fails to the side of staying quiet about a date it
cannot place:

* a line is cut into clauses at a newline, ``" · "``, ``"; "`` or ``" | "``; the clause
  is the unit that is stale, not the paragraph around it;
* a clause is stale when the LATEST date it names is before ``today`` AND it looks
  forward (it says something is due, pending, asked, unknown or still to do): a past
  date that only labels when something happened is a record, not a stale line. Dates are read
  as ``YYYY-MM-DD`` (also at the front of an ISO timestamp), ``MM-DD`` (the year nearest
  to today), ``Nov 1`` / ``Nov 1st`` / ``Nov 10-12`` (a range runs to its last day; the year nearest
  to today, or the year when one follows: ``Nov 1, 2027``) and ``in November`` (that month's last day; a month that ended
  more than a month ago is read as next year's);
* a date that records when something happened or was true is no deadline and never
  makes a clause stale: one right after a completed-act verb (``landed 11-25``,
  ``decided on Nov 3``), and an as-of stamp (``as of 11-28``, ``since 11-20``). A
  future date is never read as an event, and a verb with a modal or negation before it
  (``to be merged 11-30``, ``not sent 11-02``) is not a completed act. An as-of stamp is a
  search handle and a record of when a line was last true, not a clock: a line stamped
  long ago is not listed for that reason alone. A date in parentheses inside a bold label
  that ends in a colon (``**SOURCING RULE (08-21):**``) is a since-date, so a deadline
  written that way is not reported unless the parentheses hold a forward cue (``(due 11-24)``);
* text in backticks is skipped (a path like ```notes/2026-10-29-x``` names a folder).

Accepted limits, each a choice: a year-less date is read in the year nearest to today, so one
more than about six months back reads as next year's and is not listed; month names are
matched with a capital (``Nov 1``, not ``nov 1``); the completed-act verbs are a fixed list;
a date glued to a word (``v11-01``, ``release-v2026-10-01``) is an identifier, not a date; a year
written without a comma after the day (``Nov 5 2026``) counts only within five years back and twenty ahead, else
it is a count (``Nov 5 2000 users``) and the date is read year-less; a plain ``10-12`` is read as MM-DD whether
it is a date or a range of numbers.

It cannot tell a decision's date from a deadline unless a verb or stamp says which, so
what it lists is a question for the reader ("is this still true?"), never a verdict.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Iterator

__all__ = ["StaleLine", "latest_date", "find_stale", "by_line", "format_report"]

# YYYY-MM-DD, also at the front of an ISO timestamp (2026-11-28T10:00)
# (a date glued to a word is an identifier, not a date: release-v2026-10-01, v11-01)
_FULL_DATE_RE = re.compile(r"(?<![A-Za-z0-9-])(\d{4})-(\d{2})-(\d{2})(?![\d-])")
# MM-DD, but not $10-12k, 10-12h, 10:30-11:00 or a part of a longer dash chain
_SHORT_DATE_RE = re.compile(r"(?<![A-Za-z0-9.:/$-])(\d{2})-(\d{2})(?![\d/-]|[A-Za-z%])")
_MONTH_NAMES = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# "Nov 1", "Dec 10th", "Nov 10-12", "Nov 1, 2027": a month name (never a word that merely starts like one),
# a day (or a range of days), and a year when one follows (see _YEAR_WINDOW for one with no comma)
_MONTH_DAY_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_NAMES})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:[-–](?P<day2>\d{{1,2}})(?:st|nd|rd|th)?(?!\d))?"  # "Nov 10-12": the range runs to its last day
    rf"(?:(?:(?P<comma>,)\s*|\s+)(?P<year>\d{{4}})(?!\d)|(?!\d|:\d))"  # only a clock time ("Nov 10:30") vetoes a day
)
_YEAR_WINDOW = (-5, 20)  # a year with no comma before it is a year only near today ("Nov 5 2000 users" is a count)
_IN_MONTH_RE = re.compile(rf"\bin (?P<mon>{_MONTH_NAMES})\b(?!\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?!\d))")  # "in Nov 4" is a day, "in Nov 2026" is the month
# the lookbehind keeps a long run of spaces linear (without it each space is a start point)
_CLAUSE_SEP = re.compile(r"(?<=\S)[ \t]+·[ \t]+|(?<=\S);[ \t]+|(?<=\S)[ \t]+\|[ \t]+")
_TICK_RE = re.compile(r"`([^`\n]+)`")
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
# a date as an event or stamp names it: full, MM-DD or "Nov 1"
_ANY_DATE = (
    rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}(?![\d-])|\d{{1,2}}-\d{{1,2}}(?![\d-])|"
    rf"{_MONTH_NAMES}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:[-–]\d{{1,2}}(?:st|nd|rd|th)?)?(?:(?:,\s*|\s+)\d{{4}})?(?![\d-])"
)

# A date right after a verb that names a completed act records WHEN it happened.
# `extended` also moves a date, so `extended 11-26` is an event only when the clause
# says the extension has no end; bare, the date stays a deadline. The verbs are only
# ones that cannot also read as an adjective or move a date (no fixed, closed, paid,
# pushed, rotated). Verbs are case-insensitive, month names are not (`maybe 11-20`).
_EVENT_DATE_RE = re.compile(
    r"(?<![\w-])(?P<v>(?i:extended|landed|merged|released|sent|ruled|decided|filed|shipped|"
    r"published|answered|seated|launched|resolved|approved|granted|deployed|wrote))"
    rf"\s+(?i:on\s+|at\s+|in\s+)?(?P<d>{_ANY_DATE})"
)
# An as-of stamp: when the line was last known true, never a deadline.
_STAMP_RE = re.compile(rf"(?<![\w-])(?i:as[ -]of|since)\s+(?P<d>{_ANY_DATE})")
_OPEN_ENDED = re.compile(r"\bno (?:end|expiry|expiration) date\b|\bopen[- ]ended\b|\bindefinite", re.I)
# the words (up to two) right before a marker that turn it into its opposite
_NEGATED_BEFORE = re.compile(r"(?:\b(?:not|never|no longer)|n['’]t)\s+(?:\w+\s+)?$", re.I)
# a modal, a negation, `to be`, or a conditional in the same short stretch before the verb
# (not a bare `to` or `be`: "moved to main and merged 11-25" is a completed act)
_NOT_DONE = re.compile(
    r"(?:\b(?:to be|will|would|must|should|can|may|might|not|never|needs? to|yet|until|if|once)\b"
    r"|n['’]t\b)[^.;,]{0,40}$",
    re.I,
)
# A date in parentheses inside a bold label is a since-date, never a deadline:
# "**SOURCING RULE (08-21):** read the docs first", "**RESET (08-27, outranks every commit):**".
# A bare date in a bold label ("**MON 11-30:**") has no parentheses and still counts.
# Only a label (the bold span ends with a colon) is read this way: "**due (11-24)**" is bold
# prose, not a label, and its date stays a deadline; so does a forward cue inside the parentheses.
_BOLD_RE = re.compile(r"\*\*[^*\n]+:\*\*")
_PAREN_RE = re.compile(r"\([^)\n]*\)")
_NOT_DONE_REACH = 80  # characters before a verb that are searched for a modal (keeps a long line linear)
_EVENT_RECENT_DAYS = 30
"""Only a RECENT event date is stripped: an older year-less date can resolve to the wrong
year, so it stays a date, the side that flags the clause."""

# A past date makes a clause stale only when the clause also looks forward: it says
# something is due, pending, asked, unknown or still to do. A memory file is full of dates
# that merely label when a thing happened ("(Jun 9)", "10-26: he said"), and listing those
# would bury the few lines that matter. The list is a fixed, small lexicon: a forward line
# phrased with none of these words is not found (the reader stays quiet about what it
# cannot place), and a record line that uses one is listed (a question, not a verdict).
_FORWARD_CUE = re.compile(
    r"(?<![\w-])(?:due|deadline|by|before|until|till|next|will|won['’]t|expects?|expected|"
    r"scheduled|planned|plans?|pending|waiting|awaiting|waits|open|outcome|unknown|unclear|tbd|"
    r"todo|to[- ]do|to be|needs?|must|should|ask|check|re-?check|follow[- ]?up|remind(?:er)?|"
    r"verify|confirm|not yet|tomorrow|tonight|upcoming|soon|starts?|begins?|ends?|expires?|"
    r"resets?|renews?|owes?|owed|blocked|on hold)(?![\w-])|\?",
    re.I,
)


@dataclass(frozen=True)
class StaleLine:
    """One clause of the memory file that is past its date."""

    line: int
    """1-based line number in the text read."""
    text: str
    """The clause, stripped."""
    date: date
    """The latest date the clause names; it is before the day read."""
    line_text: str = ""
    """The whole line the clause sits in, stripped (a clause can be a fragment of it)."""


def _nearest(today: date, m: int, d: int) -> date | None:
    """The valid date with this month and day nearest to today (last, this or next year)."""
    cands = []
    for y in (today.year - 1, today.year, today.year + 1):
        try:
            cands.append(date(y, m, d))
        except ValueError:
            continue
    return min(cands, key=lambda c: abs((c - today).days), default=None)


def _dates(clause: str, today: date) -> list[date]:
    """Every full, MM-DD and month-name date in ``clause``."""
    found: list[date] = []
    for m in _FULL_DATE_RE.finditer(clause):
        try:
            found.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
        except ValueError:
            pass
    rest = clause
    for m in _MONTH_DAY_RE.finditer(clause):
        mon, day = _MONTHS[m.group("mon")[:3].lower()], int(m.group("day"))
        year = int(m.group("year")) if m.group("year") else None
        if year is not None and not m.group("comma") and not (
            today.year + _YEAR_WINDOW[0] <= year <= today.year + _YEAR_WINDOW[1]
        ):
            year = None  # a count ("Nov 5 2000 users"), not a year
        ends = [int(m.group("day2")), day] if m.group("day2") and int(m.group("day2")) > day else [day]
        for d in ends:  # a range runs to its last day; an end that is no real day falls back to the first
            try:
                got = date(year, mon, d) if year is not None else _nearest(today, mon, d)
            except ValueError:
                got = None
            if got:
                found.append(got)
                break
        rest = rest[: m.start()] + " " * (m.end() - m.start()) + rest[m.end():]  # "10-12" in "Nov 10-12" is no MM-DD
    for m in _SHORT_DATE_RE.finditer(rest):
        d = _nearest(today, int(m.group(1)), int(m.group(2)))
        if d:
            found.append(d)
    return found


def _open_end_after(rest: str) -> bool:
    """``rest`` (the clause text after a verb and its date) asserts an open end, not negated."""
    return any(not _NEGATED_BEFORE.search(rest[: m.start()]) for m in _OPEN_ENDED.finditer(rest))


def _explicit_year(token: str) -> bool:
    return bool(re.match(r"\d{4}-|[A-Za-z]+\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:[-–]\d{1,2}(?:st|nd|rd|th)?)?(?:,\s*|\s+)\d{4}", token))


def _strip_records(clause: str, today: date) -> str:
    """``clause`` without the dates that record a completed event or an as-of stamp."""

    def event(m: re.Match[str]) -> str:
        found = _dates(m.group("d"), today)
        if not found:
            return m.group(0)
        top = max(found)
        recent = top <= today if _explicit_year(m.group("d")) else (
            today - timedelta(days=_EVENT_RECENT_DAYS) <= top <= today
        )
        if m.group("v").lower() == "extended" and not _open_end_after(clause[m.end():]):
            return m.group(0)
        if not recent or _NOT_DONE.search(clause[max(0, m.start() - _NOT_DONE_REACH): m.start()]):
            return m.group(0)  # a future date is a deadline; a modal or negation is no completed act
        return " "

    def stamp(m: re.Match[str]) -> str:
        found = _dates(m.group("d"), today)
        return " " if found and max(found) <= today else m.group(0)

    return _STAMP_RE.sub(stamp, _EVENT_DATE_RE.sub(event, _unlabel(clause)))


def latest_date(clause: str, today: date) -> date | None:
    """The latest deadline-style date ``clause`` names, or ``None``.

    A clause carrying 10-31 and 11-15 is not past until 11-15. Dates that record an
    event or an as-of stamp are not counted (see the module docstring).
    """
    clause = _strip_records(clause, today)
    clause = _TICK_RE.sub(" ", clause)
    found = _dates(clause, today)
    for m in _IN_MONTH_RE.finditer(clause):  # "in November" runs to that month's last day
        mo = _MONTHS[m.group("mon")[:3].lower()]
        for y in (today.year - 1, today.year, today.year + 1):
            end = date(y, mo, calendar.monthrange(y, mo)[1])
            if end >= today - timedelta(days=31):
                found.append(end)
                break
    return max(found) if found else None


def _unlabel(text: str) -> str:
    """``text`` with the parenthesised since-dates of its bold labels blanked (see ``_BOLD_RE``)."""
    def label(m: re.Match[str]) -> str:
        return _PAREN_RE.sub(lambda p: p.group(0) if _FORWARD_CUE.search(p.group(0)) else " ", m.group(0))

    return _BOLD_RE.sub(label, text)


def _clauses(text: str) -> Iterator[tuple[int, str, str]]:
    for n, line in enumerate(text.split("\n"), 1):
        whole = line.strip()  # once per line: stripping it per clause is quadratic on a line of many clauses
        # a label is blanked before the line is cut at ";", so "(08-27; outranks...)" is not cut mid-label
        for part in _CLAUSE_SEP.split(_unlabel(line)):
            if part.strip():
                yield n, part.strip(), whole


def find_stale(text: str | None, today: date) -> list[StaleLine]:
    """The clauses of ``text`` whose latest date is before ``today``, in file order.

    Never raises on odd text: a clause it cannot read is simply not listed.
    """
    if not text:
        return []
    out: list[StaleLine] = []
    for n, clause, line in _clauses(text):
        try:
            d = latest_date(clause, today)
        except (ValueError, OverflowError):
            continue
        if d is not None and d < today and _FORWARD_CUE.search(_TICK_RE.sub(" ", clause)):
            out.append(StaleLine(n, clause, d, line))
    return out


def _one_line(text: str) -> str:
    """``text`` on one display row: a CR, vertical tab or Unicode line break inside it must not start another."""
    return " ".join(re.sub(r"[\x00-\x08\x0e-\x1f\x7f]", " ", text).split())  # also ESC and the other C0 controls


def by_line(stale: list[StaleLine]) -> list[tuple[int, str, list[date], list[str]]]:
    """The stale clauses grouped by the physical line they sit in: ``(line number, the whole line,
    the dates that put it past, the stale clauses)``, in file order. The one unit the report and
    the JSON count in."""
    grouped: dict[int, tuple[str, set[date], list[str]]] = {}
    for s in stale:
        _, dates, clauses = grouped.setdefault(s.line, (s.line_text or s.text, set(), []))
        dates.add(s.date)
        clauses.append(s.text)
    return [(n, grouped[n][0], sorted(grouped[n][1]), grouped[n][2]) for n in sorted(grouped)]


def format_report(stale: list[StaleLine], today: date) -> str:
    """What ``anneal-memory stale`` and the ``stale`` tool print: each stale line once, with its line number
    and the date or dates that put it past."""
    rows = by_line(stale)
    if not rows:
        return f"No line of the memory file is past its date (read as of {today.isoformat()})."
    head = f"{len(rows)} line(s) of the memory file are past their date (read as of {today.isoformat()}):"
    return "\n".join([head, *(
        f"- line {n}, dated {', '.join(d.isoformat() for d in dates)}: {_one_line(text)}"
        for n, text, dates, _ in rows)])

