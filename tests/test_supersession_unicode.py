"""The supersession floor reads words in every script (F22): Unicode word
characters, NFC-normalised, combining marks kept inside a word, and character
bigrams for runs of scripts written without spaces. Pure-ASCII text tokenizes
exactly as before."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest

from anneal_memory import Store
from anneal_memory import store as store_mod
from anneal_memory.store import SupersessionError, _meaningful_words


def _old_words(text: str) -> set[str]:
    """The tokenizer before F22, for the ASCII comparison."""
    return {w for w in re.split(r"[^a-zA-Z0-9]+", text.lower())
            if len(w) > 2 and w not in store_mod._STOP_WORDS}


@pytest.fixture
def store(tmp_path: Path):
    with Store(tmp_path / "memory.db") as s:
        yield s


UPDATES = [
    ("Встреча с клиентом перенесена на пятницу", "Встреча с клиентом перенесена на понедельник"),
    ("Η συνάντηση με τον πελάτη είναι την Παρασκευή", "Η συνάντηση με τον πελάτη μεταφέρθηκε τη Δευτέρα"),
    ("会議は金曜日に移動しました", "会議は月曜日に移動しました"),
    ("客户会议改到周五", "客户会议改到周一"),
    ("ประชุมลูกค้าย้ายไปวันศุกร์", "ประชุมลูกค้าย้ายไปวันจันทร์"),
    ("ग्राहक की बैठक शुक्रवार को है", "ग्राहक की बैठक सोमवार को है"),
]


@pytest.mark.parametrize("old,new", UPDATES)
def test_an_update_in_a_non_latin_script_can_supersede(store, old, new):
    was = store.record(old, "decision")
    now = store.record(new, "decision", supersedes=[was.id])
    assert store.recall().episodes[0].id == now.id
    assert [e.id for e in store.recall().episodes] == [now.id]  # the old one is hidden


@pytest.mark.parametrize("old,new", [
    ("Встреча с клиентом перенесена на пятницу", "Купить молоко и хлеб завтра утром"),
    ("会議は金曜日に移動しました", "新しいノートパソコンを注文した"),
])
def test_an_unrelated_text_in_the_same_script_is_still_refused(store, old, new):
    was = store.record(old, "decision")
    with pytest.raises(SupersessionError, match="shares too little"):
        store.record(new, "decision", supersedes=[was.id])


def test_combining_marks_stay_inside_a_word():
    assert _meaningful_words("हिन्दी भाषा") == {"हिन्दी", "भाषा"}
    nfd = unicodedata.normalize("NFD", "Café Zürich")
    assert _meaningful_words(nfd) == _meaningful_words("Café Zürich") == {"café", "zürich"}


def test_spaceless_runs_are_read_as_bigrams():
    assert _meaningful_words("会議は") == {"会議", "議は"}
    assert _meaningful_words("猫") == {"猫"}
    assert _meaningful_words("sqlで集計") == {"sql", "で集", "集計"}


@pytest.mark.parametrize("text", [
    "The kettle_is blue, 3 cups; IDs a1b2 & x_y_z -- done!",
    "snake_case and CamelCase42 and 1234567 at 12:30",
    "", "   ", "a b c", "it's the__end",
])
def test_ascii_text_tokenizes_exactly_as_before(text):
    assert _meaningful_words(text) == _old_words(text)
