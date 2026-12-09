"""NUL and unpaired surrogates in extraction output.

Postgres text and jsonb refuse both ("\u0000 cannot be converted to text"),
so one stray character in a section used to fail the whole poster. They are
removed before the metadata row is built.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import job_worker as jw  # noqa: E402


def test_strings_lose_nul_and_lone_surrogates():
    assert jw.strip_unstorable_text("a\x00b") == "ab"
    assert jw.strip_unstorable_text("x\ud800y\udfffz") == "xyz"
    # A real non-BMP character is one code point in Python, not a surrogate.
    assert jw.strip_unstorable_text("ok \U0001F600 é") == "ok \U0001F600 é"


def test_surrogate_pairs_become_the_character():
    # An emoji written as a UTF-16 pair is kept as the one character.
    assert jw.strip_unstorable_text("hi 😀!") == "hi \U0001F600!"
    # A lone half on either side is still dropped.
    assert jw.strip_unstorable_text("\udc00😀\ud83d") == "\U0001F600"


def test_colliding_keys_keep_the_clean_one():
    out = jw.strip_unstorable_text({"title\x00": "dirty", "title": "clean"})
    assert out == {"title": "clean"}
    out = jw.strip_unstorable_text({"title": "clean", "ti\x00tle": "dirty"})
    assert out == {"title": "clean"}
    # Two dirty keys that clean to the same name: the first one stays.
    out = jw.strip_unstorable_text({"a\x00": 1, "\x00a": 2})
    assert out == {"a": 1}


def test_nested_values_are_cleaned_and_others_kept():
    data = {
        "title\x00": "T\x00itle",
        "content": {"sections": [{"sectionTitle": "Intro", "sectionContent": "a\x00b"}]},
        "creators": [("Ann\x00", 1)],
        "count": 3,
        "flag": None,
        "ratio": 0.5,
    }
    out = jw.strip_unstorable_text(data)
    assert out == {
        "title": "Title",
        "content": {"sections": [{"sectionTitle": "Intro", "sectionContent": "ab"}]},
        "creators": [["Ann", 1]],
        "count": 3,
        "flag": None,
        "ratio": 0.5,
    }
    # The input is not changed.
    assert data["content"]["sections"][0]["sectionContent"] == "a\x00b"


def test_saved_row_has_no_nul_escape():
    extraction = {
        "titles": [{"title": "A poster\x00"}],
        "content": {"sections": [{"sectionTitle": "Methods", "sectionContent": "x\x00y"}]},
    }
    row = jw._extraction_to_metadata_row(jw.strip_unstorable_text(extraction))
    dumped = json.dumps(row)
    assert "\u0000" not in dumped and "\\u0000" not in dumped


class _Cursor:
    def __init__(self, calls):
        self.calls = calls

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.calls.append(params)


class _Conn:
    def __init__(self):
        self.calls = []

    def cursor(self):
        return _Cursor(self.calls)

    def commit(self):
        pass


def test_save_poster_metadata_sends_clean_values():
    conn = _Conn()
    extraction = {
        "titles": [{"title": "Bad\x00 title"}],
        "descriptions": [{"description": "D\x00", "descriptionType": "Abstract"}],
        "content": {"sections": [{"sectionTitle": "R", "sectionContent": "r\x00"}]},
    }
    jw.save_poster_metadata(conn, 7, extraction)
    assert conn.calls
    for params in conn.calls:
        for value in params or ():
            if isinstance(value, str):
                assert "\x00" not in value and "\u0000" not in value
