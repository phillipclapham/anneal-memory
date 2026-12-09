"""Dated state: which lines of a memory file are past their date.

A memory file is read as fact at the start of every session. A line that names a
date goes stale once that date has passed ("silent by Tue 11-03", "cap back to 30 on 11-29") and
keeps loading as fact until a rewrite happens to drop it. This module finds those
lines, with no model call and no dependency, so an operator or a host can read them
(``anneal-memory stale``, the ``stale`` MCP tool, ``find_stale``). The wrap prompt does
not use it: a replay of a prompt that listed these lines to the model did not beat the
4.0 prompt (see the CHANGELOG), so the wrap prompt carries no stale-line block and no date rule.

The reader is deliberately small and fails to the side of staying quiet about a date it
cannot place:

* a line is cut into clauses at a newline, ``" · "``, ``"; "`` or ``" | "``; the clause
  is the unit that is stale, not the paragraph around it;
* a clause is stale when the LATEST date it names is before ``today`` AND it looks
  forward (it says something is due, pending, asked, unknown or still to do): a past
  date that only labels when something happened is a record, not a stale line. Dates are read
  as ``YYYY-MM-DD`` (also at the front of an ISO timestamp), ``MM-DD`` (the year nearest
  to today), ``Nov 1`` / ``Nov 1st`` (the year nearest to today, or the year when one
  follows: ``Nov 1, 2027``), ``Nov 10-12`` (a range, read at its end), and ``in November`` (that month's last day; a month that ended
  more than a month ago is read as next year's);
* a date that records when something happened or was true is no deadline, and is
  dropped from the reading, in two cases: one right after a completed-act verb
  (``landed 11-25``, ``decided on Nov 3``) when it carries a year or falls in the last
  30 days (an older year-less one stays a date, so the line can still be listed; the verb
  ``extended`` is the exception: ``extended 11-26`` stays a deadline unless the clause says
  later on that the extension has no end, e.g. ``open-ended``), and an
  as-of stamp (``as of 11-28``, ``since 11-20``), which is dropped whatever day it reads. A
  future date is never read as an event, and a verb with a modal or negation before it
  (``to be merged 11-30``, ``not sent 11-02``) is not a completed act. An as-of stamp is a
  search handle and a record of when a line was last true, not a clock: a line stamped
  long ago is not listed for that reason alone. A date in parentheses inside a bold label
  that ends in a colon (``**SOURCING RULE (08-21):**``) is a since-date, so a deadline
  written that way is not reported unless the parentheses hold a forward cue (``(due 11-24)``);
* a parenthesis that holds only a date and attribution words (``(Phill 11-29 22:38)``, ``(see Standing, 11-29)``),
  or a bare date in a frame that opens "On ..." or "During ..." (at the start of a line, bullet or quote, or right after ". ", ": ", "; ", "! " or "? ") and is followed at once by its speaker (``On day one (11-30), he said``), says who ruled when and is no deadline;
  a forward cue inside it (``(due 11-24)``) keeps it;
* text in backticks is skipped (a path like ```notes/2026-10-29-x``` names a folder).

Accepted limits, each a choice: a year-less date is read in the year nearest to today, so one
more than about six months back reads as next year's and is not listed; month names are
matched with a capital (``Nov 1``, not ``nov 1``); the completed-act verbs are a fixed list;
a date glued to a word (``v11-01``, ``release-v2026-10-01``) is an identifier, not a date;
``10-12`` before a short fixed list of plural nouns that are always counts (``10-12 people``, hours, weeks) is a count, a parenthesis longer than 200 characters is not read as a label's since-date, and a bare year after
a month name is read only as 2020-2099 (``Dec 20 1500 words`` is a count; a year after a comma is any
20xx). Also bounded, not fixed: the only speaker name the attribution rules know is one first name (``_SPEAKER_NAMES``), so ``(Alex 11-29)`` is listed; a deadline word AFTER an attribution parenthesis (``Invoice (his 11-24) pending``) or more than 20 characters before it; a speaker-after-date frame whose clause opens "On" but whose date is the deadline he gave; a range that wraps a month (``Nov 30-2``), ``Nov 10: x`` (a colon after a lone
day), ``10-12 days`` (a real date also reads that way) and the two-word reach of a negation before ``open-ended``; in
an attribution parenthesis, a backtick span or non-ASCII word inside it, a lowercase month name, a deadline word
that sits inside an earlier parenthesis, and ``(Phill ruled 11-24)`` (``ruled`` is also a completed-act verb).

It cannot tell a decision's date from a deadline unless a verb or stamp says which, so
what it lists is a question for the reader ("is this still true?"), never a verdict.
"""
from __future__ import annotations

import bisect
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
_SHORT_DATE_RE = re.compile(
    r"(?<![A-Za-z0-9.:/$-])(\d{2})-(\d{2})(?![\d/-]|:\d|[A-Za-z%])"
)
# "10-12 people" is a count range, not October 12: an ascending pair before a noun that is always a count
_COUNT_NOUN_RE = re.compile(r"\s+(?:people|persons|hours|minutes|weeks|months|years)(?![\w-])", re.I)
_MONTH_NAMES = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
# "Nov 1", "Dec 10th", "Nov 1, 2027": a month name (never a word that merely starts like one),
# a day, and a year when one follows
# A range ("Nov 10-12", no spaces around the dash) is read at its end. A year after a comma is any 20xx; a bare
# "Dec 20 2027" year is 2020-2099, so "Dec 20 1500 words" is a count. "Nov 1, 2027: x" is a year followed by a
# colon and "Nov 10-12: x" a range followed by one, while "Nov 10:30" is a time.
_MONTH_DAY_RE = re.compile(
    rf"\b(?P<mon>{_MONTH_NAMES})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:[-\u2013](?P<day2>\d{{1,2}})(?:st|nd|rd|th)?)?"
    rf"(?:,\s+(?P<yc>20\d{{2}})(?!\d|-\d)|\s+(?P<ys>20[2-9]\d)(?!\d|-\d)"
    rf"|(?(day2)(?!\d|:\d|[A-Za-z%])|(?![\d:])))"
)
_IN_MONTH_RE = re.compile(rf"\bin (?P<mon>{_MONTH_NAMES})\b(?!\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?!\d))(?:,?\s+(?P<year>20\d{{2}})\b)?")  # "in Nov 4" is a day, "in Nov 2026" is the month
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
    rf"{_MONTH_NAMES}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:[-\u2013]\d{{1,2}}(?:st|nd|rd|th)?)?"
    rf"(?:,\s+20\d{{2}}|\s+20[2-9]\d)?(?!\d|-\d|:\d)"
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
    r"(?:\b(?:to be|will|would|must|should|can|(?-i:may)|might|not|never|needs? to|yet|until|if|once)\b"
    r"|n['’]t\b)[^.;,]{0,40}$",
    re.I,
)
# A date in parentheses inside a bold label is a since-date, never a deadline:
# "**SOURCING RULE (08-21):** read the docs first", "**RESET (08-27, outranks every commit):**".
# A bare date in a bold label ("**MON 11-30:**") has no parentheses and still counts.
# Only a label (the bold span ends with a colon) is read this way: "**due (11-24)**" is bold
# prose, not a label, and its date stays a deadline; so does a forward cue inside the parentheses.
_BOLD_RE = re.compile(r"\*\*[^*\n]+:\*\*")
_PAREN_RE = re.compile(r"\([^)\n]{0,200}\)")  # bounded: an unclosed "(" would otherwise rescan to the line end each time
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
    month_days = list(_MONTH_DAY_RE.finditer(clause))
    starts = [w.start() for w in month_days]  # matches never overlap, so both lists are in order
    for m in _SHORT_DATE_RE.finditer(clause):
        i = bisect.bisect_right(starts, m.start()) - 1
        if i >= 0 and m.end() <= month_days[i].end():
            continue  # the "10-12" of "Nov 10-12" is a day range, not October 12
        if 10 <= int(m.group(1)) < int(m.group(2)) and _COUNT_NOUN_RE.match(clause, m.end()):
            continue
        d = _nearest(today, int(m.group(1)), int(m.group(2)))
        if d:
            found.append(d)
    for m in month_days:
        mon = _MONTHS[m.group("mon")[:3].lower()]
        # a range is read at its end; an end day that is no day of the month ("Nov 29-31") falls back to its start
        days = [int(m.group("day"))]
        if m.group("day2") and int(m.group("day2")) > days[0] >= 1:
            days.insert(0, int(m.group("day2")))
        year = m.group("yc") or m.group("ys")
        for day in days:
            if year:
                try:
                    found.append(date(int(year), mon, day))
                except ValueError:
                    continue
            else:
                d = _nearest(today, mon, day)
                if not d:
                    continue
                found.append(d)
            break
    return found


def _open_end_marks(text: str) -> list[int]:
    """The start of every open-end marker in ``text`` that is not negated just before it."""
    # A span of 1 to 4 ticks becomes one word, same length so offsets stay; the spaces at its edges keep a marker beside it a word of its own.
    text = re.sub(
        r"(?<!`)(`{1,4})(?!`)[^`\n]+?(?<!`)\1(?!`)", lambda b: " " + "_" * (len(b.group(0)) - 2) + " ", text
    )
    return [
        m.start() for m in _OPEN_ENDED.finditer(text)
        if not _NEGATED_BEFORE.search(text[max(0, m.start() - 200): m.start()])
    ]


def _explicit_year(token: str) -> bool:
    return bool(re.match(r"\d{4}-|[A-Za-z]+\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:[-\u2013]\d{1,2}(?:st|nd|rd|th)?)?,?\s+\d{4}", token))


def _strip_records(clause: str, today: date) -> str:
    """``clause`` without the dates that record a completed event or an as-of stamp."""

    text = _unlabel(clause)
    open_ends = _open_end_marks(text)  # once per clause: one scan per `extended` match was quadratic

    def event(m: re.Match[str]) -> str:
        found = _dates(m.group("d"), today)
        if not found:
            return m.group(0)
        top = max(found)
        recent = top <= today if _explicit_year(m.group("d")) else (
            today - timedelta(days=_EVENT_RECENT_DAYS) <= top <= today
        )
        if m.group("v").lower() == "extended" and not (open_ends and open_ends[-1] >= m.end()):
            return m.group(0)
        if not recent or _NOT_DONE.search(text[max(0, m.start() - _NOT_DONE_REACH): m.start()]):
            return m.group(0)  # a future date is a deadline; a modal or negation is no completed act
        return " "

    def stamp(m: re.Match[str]) -> str:
        found = _dates(m.group("d"), today)
        return " " if found else m.group(0)  # a stamp is never a deadline, whatever day is read

    return _STAMP_RE.sub(stamp, _EVENT_DATE_RE.sub(event, text))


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
        if m.group("year"):  # "in November 2027" is that month of that year
            y = int(m.group("year"))
            found.append(date(y, mo, calendar.monthrange(y, mo)[1]))
            continue
        for y in (today.year - 1, today.year, today.year + 1):
            end = date(y, mo, calendar.monthrange(y, mo)[1])
            if end >= today - timedelta(days=31):
                found.append(end)
                break
    return max(found) if found else None


# A parenthesis that only says WHO ruled WHEN is an attribution, never a deadline:
# "(Phill 11-29 22:38; 11-30 14:05)", "(see Standing, 11-29)", "On day one (11-30), he said".
# The one first name the reader knows as a speaker: the memory file it was built for is written about one person.
# Any other name in "(Alex 11-29)" is not an attribution here and the line is listed (fail-closed).
# A caller-supplied list of speakers is the real fix (a public-API design call, not built).
# Lowercase and never empty: _ATTRIB_WORDS compares lowercased words, and an empty list would make _SAID_AFTER match a bare speech verb.
_SPEAKER_NAMES = ("phill",)
_ATTRIB_WORDS = frozenset({*_SPEAKER_NAMES, "his", "her", "their", "per", "see", "standing", "ruling"})
_ATTRIB_DATE_RE = re.compile(_ANY_DATE)
# a bare "(11-30)" is an attribution only in a frame that opens "On ..." or "During ..." (line, bullet or quote start, or after ". ", ": ", "; ", "! ", "? ") and has its
# speaker right after it: "On day one (11-30), he said"
_SAID_AFTER = re.compile(
    r"[ \t]*,?[ \t]+(?:he|she|they|" + "|".join(map(re.escape, _SPEAKER_NAMES)) + r")[ \t]+(?:said|ruled|wrote)\b", re.I
)
_OCCASION_BEFORE = re.compile(
    r"(?:^[ \t]*(?:[-*+>][ \t]+)*|[.;:!?][ \t]+)(?:On|During)[ \t]+[^();:.?!|·\n]{1,50}\Z", re.M
)
_CUE_BEFORE_REACH = 20  # characters before "(" searched for a deadline word ("due (Phill 11-24)")


def _unattribute(text: str) -> str:
    """``text`` with the parentheses that hold a date and only attribution words blanked. A forward cue
    inside ("(due 11-24)") or just before the parenthesis ("due (Phill 11-24)") keeps it; a bare date counts only
    in a frame that opens "On ..." or "During ..." (see _OCCASION_BEFORE) with its speaker and a speech verb right after it
    ("On day one (11-30), he said")."""
    def paren(m: re.Match[str]) -> str:
        inner = m.group(0)[1:-1]
        if not _ATTRIB_DATE_RE.search(inner) or _FORWARD_CUE.search(inner):
            return m.group(0)
        if _FORWARD_CUE.search(text, max(0, m.start() - _CUE_BEFORE_REACH), m.start()):
            return m.group(0)  # "due (Phill 11-24)": the deadline word outside still makes it a deadline
        words = re.findall(r"[A-Za-z][\w'-]*", _ATTRIB_DATE_RE.sub(" ", inner))
        if words:
            return " " if all(w.lower() in _ATTRIB_WORDS for w in words) else m.group(0)
        # a bare date is an attribution only in an "On <occasion> (11-30), he said" frame; "Go live (11-30), he said" is a deadline
        occasion = _OCCASION_BEFORE.search(text, max(0, m.start() - 60), m.start())
        return " " if occasion and _SAID_AFTER.match(text, m.end()) else m.group(0)

    return _PAREN_RE.sub(paren, text)


def _unlabel(text: str) -> str:
    """``text`` with the parenthesised since-dates of its bold labels, and the attribution parentheses, blanked
    (see ``_BOLD_RE`` and ``_unattribute``)."""
    def label(m: re.Match[str]) -> str:
        return _PAREN_RE.sub(lambda p: p.group(0) if _FORWARD_CUE.search(p.group(0)) else " ", m.group(0))

    return _unattribute(_BOLD_RE.sub(label, text))


def _clauses(text: str) -> Iterator[tuple[int, str, str]]:
    for n, line in enumerate(text.split("\n"), 1):
        # a label is blanked before the line is cut at ";", so "(08-27; outranks...)" is not cut mid-label
        plain = _unlabel(line)
        masked = _TICK_RE.sub(lambda t: "x" * len(t.group(0)), plain)  # a separator inside backticks is code
        start = 0
        for sep in [*_CLAUSE_SEP.finditer(masked), None]:
            part = plain[start: sep.start() if sep else len(plain)]
            if part.strip():
                yield n, part.strip(), line.strip()
            if sep:
                start = sep.end()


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
    return " ".join(re.sub(r"[\x00-\x08\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]", " ", text).split())  # also ESC, the other C0 and C1 controls, and the bidi overrides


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

