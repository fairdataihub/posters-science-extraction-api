"""ORCID iDs for people named in an organizer's sheet.

Extraction looks up ORCIDs for the authors it reads from a poster. When a sheet
replaces those authors, its people need the same lookup. This runs poster2json's
lookup on them with the same rules: an affiliation is required, ORCID must return
exactly one person, and that person's names must equal the query (case and
accents aside). Affiliations are also searched under ROR's name for them.
"""

import time

MAX_PEOPLE = 200
# The grid has 10 affiliation slots; more would only add ROR/ORCID searches.
MAX_AFFILIATIONS = 10
# The API serves one request at a time, so a long lookup holds up /health
# (checked every 30s, 10s timeout, 3 retries). Stop starting lookups after this.
DEADLINE_SECONDS = 45.0


def _clean(value) -> str:
    return " ".join(str(value or "").split())


def lookup_orcids(people: list[dict], orcid_client=None, affiliation_resolver=None,
                  deadline_seconds: float = DEADLINE_SECONDS) -> list[str]:
    """One ORCID URL (or "") per person, in order.

    people: [{given_name, family_name, affiliations: [str]}]. A person repeated
    with the same names and affiliations is looked up once. People not reached
    within deadline_seconds get "" (the organizer can still use Find ORCID).
    """
    from poster2json.http_retry import start_poster
    from poster2json.orcid import enrich_creators_orcid
    from poster2json.orcid import get_default_client as get_orcid_client

    if orcid_client is None:
        orcid_client = get_orcid_client()
    if affiliation_resolver is None:
        from poster2json.ror import get_default_client as get_ror_client
        affiliation_resolver = get_ror_client().chosen_name

    keys, creators = [], {}
    for person in people:
        given = _clean(person.get("given_name"))
        family = _clean(person.get("family_name"))
        affiliations = [a for a in (_clean(x) for x in person.get("affiliations") or []) if a]
        affiliations = affiliations[:MAX_AFFILIATIONS]
        key = (given.lower(), family.lower(), tuple(a.lower() for a in affiliations))
        keys.append(key)
        if key not in creators and given and family and affiliations:
            creators[key] = {"givenName": given, "familyName": family, "affiliation": affiliations}

    # One retry budget for the request, as extraction has one per poster.
    start_poster()
    started = time.monotonic()
    for creator in creators.values():
        if time.monotonic() - started > deadline_seconds:
            break
        enrich_creators_orcid([creator], orcid_client, affiliation_resolver=affiliation_resolver)

    found = {}
    for key, creator in creators.items():
        ids = [i.get("nameIdentifier", "") for i in creator.get("nameIdentifiers", []) if isinstance(i, dict)]
        found[key] = next((i for i in ids if "orcid.org/" in i), "")
    return [found.get(key, "") for key in keys]
