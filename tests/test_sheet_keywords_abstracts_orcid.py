"""Tracks and topics add to keywords, long abstracts warn, sheet people get ORCIDs."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sheet_mapper as sm  # noqa: E402

CURIOUS = ("Position,Track,Title,Authors,Contact Author,Contact E-Mail,Affiliation,Abstract,"
           "Website,LinkedIn,Instagram,Bluesky,X,Comment\n")


def about(result):
    return {r["title"]: r for r in result["sheets"]["About the Poster"]}


def test_track_is_added_to_keywords_not_put_in_them():
    data = CURIOUS + "1,Human Health,1 – One,Ann Lee,Ann Lee,,,Text.,no,no,no,no,no,\n"
    row = about(sm.map_sheet(data.encode(), "c.csv", []))["One"]
    assert "keywords" not in row
    assert row["keywords_added"] == "Human Health"


def test_topics_are_added_and_keywords_from_the_sheet_stay_keywords():
    sub = "#,title,authors,keywords,decision\n7,One,Ann Lee,buoys\nsensors,accept\n".replace("buoys\nsensors", '"buoys\nsensors"')
    st = "submission #,topic\n7,Marine Science\n7,sensors\n"
    tl = "topic,header?\nMarine Science,no\nsensors,no\n"
    extra = [(st.encode(), "submission_topic.csv"), (tl.encode(), "topics.csv")]
    row = about(sm.map_sheet(sub.encode(), "submission.csv", [], extra_files=extra))["One"]
    assert row["keywords"] == "buoys; sensors"
    assert row["keywords_added"] == "Marine Science"


def test_an_abstract_over_the_limit_is_kept_whole_with_a_warning():
    text = "word " * (sm.MAX_ABSTRACT_CHARS // 5 + 10)
    data = CURIOUS + f'1,Human Health,1 – One,Ann Lee,Ann Lee,,,"{text.strip()}",no,no,no,no,no,\n'
    result = sm.map_sheet(data.encode(), "c.csv", [])
    extra = result["sheets"]["Additional information"][0]
    assert extra["submission_abstract"] == text.strip()
    warning = next(w for w in result["warnings"] if w["code"] == "abstract_too_long")
    assert "10,000" in warning["message"] and "Row 2" in warning["message"]


def test_an_abstract_at_the_limit_has_no_warning():
    text = "x" * sm.MAX_ABSTRACT_CHARS
    data = CURIOUS + f"1,Human Health,1 – One,Ann Lee,Ann Lee,,,{text},no,no,no,no,no,\n"
    result = sm.map_sheet(data.encode(), "c.csv", [])
    assert "abstract_too_long" not in {w["code"] for w in result["warnings"]}


class FakeOrcid:
    enabled = True

    def __init__(self, known):
        self.known = known
        self.calls = []

    def lookup(self, given, family, affiliations):
        self.calls.append((given, family, tuple(affiliations)))
        return self.known.get((given, family))


def test_sheet_people_get_orcids_once_each_and_only_with_an_affiliation():
    pytest.importorskip("poster2json.orcid")
    from orcid_lookup import lookup_orcids

    client = FakeOrcid({("Ann", "Lee"): "0000-0001-2345-6789"})
    people = [
        {"given_name": "Ann", "family_name": "Lee", "affiliations": ["Lab A"]},
        {"given_name": "Bo", "family_name": "Chen", "affiliations": ["Lab B"]},
        {"given_name": " Ann ", "family_name": "Lee", "affiliations": ["Lab A"]},
        {"given_name": "Cy", "family_name": "Park", "affiliations": []},
    ]
    found = lookup_orcids(people, orcid_client=client, affiliation_resolver=lambda name: None)
    assert found == ["https://orcid.org/0000-0001-2345-6789", "", "https://orcid.org/0000-0001-2345-6789", ""]
    # Each person once, with their own affiliations.
    assert client.calls == [("Ann", "Lee", ("Lab A",)), ("Bo", "Chen", ("Lab B",))]


def test_sheet_lookup_caps_affiliations_and_stops_at_the_deadline():
    pytest.importorskip("poster2json.orcid")
    from orcid_lookup import MAX_AFFILIATIONS, lookup_orcids

    client = FakeOrcid({})
    many = [f"Lab {i}" for i in range(MAX_AFFILIATIONS + 5)]
    lookup_orcids([{"given_name": "Ann", "family_name": "Lee", "affiliations": many}],
                  orcid_client=client, affiliation_resolver=lambda name: None)
    assert client.calls == [("Ann", "Lee", tuple(many[:MAX_AFFILIATIONS]))]

    client = FakeOrcid({("Bo", "Chen"): "0000-0001-2345-6789"})
    people = [
        {"given_name": "Ann", "family_name": "Lee", "affiliations": ["Lab A"]},
        {"given_name": "Bo", "family_name": "Chen", "affiliations": ["Lab B"]},
    ]
    found = lookup_orcids(people, orcid_client=client, affiliation_resolver=lambda name: None,
                          deadline_seconds=-1)
    assert found == ["", ""] and client.calls == []
