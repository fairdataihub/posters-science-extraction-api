#!/usr/bin/env python3
"""
Job worker for poster extraction.

Polls the database for new ExtractionJob records, downloads the file from
Bunny storage, runs extraction via the poster2json library, and writes results
to PosterMetadata.
"""

import os
import re
import threading
import tempfile
import json
import time
from pathlib import Path
from typing import Optional
import io
import contextlib
import pymupdf
from PIL import Image

import psycopg2
import requests

import config
from poster2json import extract_poster
from poster2json.extract import log
from validation import validate_and_fix_extraction
from job_queue import claim_next_job, has_batch_columns, fail_interrupted_uploads
from scheduler import QueueScheduler
from feature_flags import FeatureContext, features_for_environment
from batch_notifications import log_startup_status, notify_finished_batches


# --- Config from config.py --------------------------------------------------


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    val = config.get_env(key) or default
    print(f"[status] {key}: {'set' if val else 'unset'}")
    return val


DATABASE_URL = _env("STAGING_DATABASE_URL")
BUNNY_PRIVATE_STORAGE = _env("BUNNY_PRIVATE_STORAGE")
BUNNY_PRIVATE_STORAGE_KEY = _env("BUNNY_PRIVATE_STORAGE_KEY")
POLL_INTERVAL_SECONDS = int(_env("POLL_INTERVAL_SECONDS") or "30")
STUCK_PROCESSING_MINUTES = int(_env("STUCK_PROCESSING_MINUTES") or "5")
EXTRACTION_LOCK_TIMEOUT_SECONDS = int(_env("EXTRACTION_LOCK_TIMEOUT_SECONDS") or "300")

THUMBNAIL_MAX_WIDTH = 1200  # px - enough for display, keeps file size small
THUMBNAIL_JPEG_QUALITY = 75  # 1-100;
_IMAGE_THUMBNAIL_EXTENSIONS = {".jpg", ".jpeg", ".png"}

BUNNY_UPLOAD_ATTEMPTS = 3
BUNNY_UPLOAD_BACKOFF_SECONDS = 2

# Set by POST /jobs/check so a freshly submitted job is claimed without waiting
# out the poll interval. The worker polls every configured database, so waking
# it works for every environment.
worker_wake_event = threading.Event()


# --- Bunny: download file ---------------------------------------------------


def download_from_bunny(file_path: str, dest_path: str) -> None:
    """
    Download a file from Bunny storage to a local path.

    file_path: Path within the storage zone (e.g. "posters/abc123/file.pdf").
    dest_path: Local path to write the file.
    """
    print(f"[status] download_from_bunny: starting file_path={file_path} -> dest_path={dest_path}")
    path = file_path.lstrip("/")
    url = f"{BUNNY_PRIVATE_STORAGE}/{path}"
    headers = {
        "AccessKey": f"{BUNNY_PRIVATE_STORAGE_KEY}",
        "Content-Type": "application/octet-stream",
    }
    total_bytes = 0
    with requests.get(url, headers=headers, timeout=120, stream=True) as resp:
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                total_bytes += len(chunk)
    print(f"[status] download_from_bunny: done, wrote {total_bytes} bytes")


def stored_object_bytes(file_path: str) -> Optional[bytes]:
    """Return the contents of an object in Bunny storage, or None if it is absent."""
    url = f"{BUNNY_PRIVATE_STORAGE}/{file_path.lstrip('/')}"
    headers = {"AccessKey": f"{BUNNY_PRIVATE_STORAGE_KEY}"}
    resp = requests.get(url, headers=headers, timeout=60)
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.content


def upload_to_bunny(file_path: str, data: bytes, content_type: str = "image/jpeg") -> None:
    """
    Upload bytes to Bunny storage at the given path.

    file_path: Path within the storage zone (e.g. "thumbnails/<env>/abc123/uuid.jpg").
    data: Raw bytes to upload.

    A PUT can fail part way through and still leave the destination directory
    behind, so each attempt is read back and retried until the stored object
    matches what was sent. Raises if every attempt fails.
    """
    path = file_path.lstrip("/")
    url = f"{BUNNY_PRIVATE_STORAGE}/{path}"
    headers = {
        "AccessKey": f"{BUNNY_PRIVATE_STORAGE_KEY}",
        "Content-Type": content_type,
    }

    last_error = None
    for attempt in range(1, BUNNY_UPLOAD_ATTEMPTS + 1):
        print(
            f"[status] upload_to_bunny: uploading {len(data)} bytes to {path} "
            f"(attempt {attempt}/{BUNNY_UPLOAD_ATTEMPTS})"
        )
        try:
            resp = requests.put(url, headers=headers, data=data, timeout=60)
            resp.raise_for_status()
            stored = stored_object_bytes(path)
            if stored == data:
                print(f"[status] upload_to_bunny: done, status={resp.status_code}")
                return
            if stored is None:
                last_error = RuntimeError("Bunny accepted the PUT but stored no object")
            else:
                last_error = RuntimeError(
                    f"Bunny accepted the PUT but stored {len(stored)} bytes that do not "
                    f"match the {len(data)} bytes sent"
                )
        except Exception as e:
            last_error = e

        print(f"[status] upload_to_bunny: attempt {attempt} failed: {last_error}")
        if attempt < BUNNY_UPLOAD_ATTEMPTS:
            time.sleep(BUNNY_UPLOAD_BACKOFF_SECONDS * attempt)

    raise RuntimeError(
        f"Upload to Bunny failed for {path} after {BUNNY_UPLOAD_ATTEMPTS} attempts: {last_error}"
    )


def generate_thumbnail_bytes(local_path: str) -> bytes:
    """
    Render the first page of a PDF file as a compressed JPEG and return the raw bytes.

    The pixmap is scaled so the width does not exceed THUMBNAIL_MAX_WIDTH, then
    encoded at THUMBNAIL_JPEG_QUALITY to keep the file size small.
    """
    print(f"[status] generate_thumbnail_bytes: opening {local_path}")
    doc = pymupdf.open(local_path)
    try:
        page = doc[0]
        # Compute scale so width <= THUMBNAIL_MAX_WIDTH (height scales proportionally)
        natural_width = page.rect.width  # points, at 72 dpi
        scale = min(1.0, THUMBNAIL_MAX_WIDTH / natural_width)
        matrix = pymupdf.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=matrix)
        jpeg_bytes = pix.tobytes("jpeg", jpg_quality=THUMBNAIL_JPEG_QUALITY)
        print(
            f"[status] generate_thumbnail_bytes: rendered {len(jpeg_bytes)} bytes (scale={scale:.2f}, quality={THUMBNAIL_JPEG_QUALITY})"
        )
        return jpeg_bytes
    finally:
        doc.close()


def generate_image_thumbnail_bytes(local_path: str) -> bytes:
    """Resize an image poster file to thumbnail dimensions and return JPEG bytes."""
    print(f"[status] generate_image_thumbnail_bytes: opening {local_path}")
    with Image.open(local_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if w > THUMBNAIL_MAX_WIDTH:
            scale = THUMBNAIL_MAX_WIDTH / w
            new_h = max(1, int(h * scale))
            img = img.resize((THUMBNAIL_MAX_WIDTH, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=THUMBNAIL_JPEG_QUALITY, optimize=True)
        jpeg_bytes = buf.getvalue()
    print(
        f"[status] generate_image_thumbnail_bytes: {len(jpeg_bytes)} bytes (quality={THUMBNAIL_JPEG_QUALITY})"
    )
    return jpeg_bytes


def generate_and_upload_thumbnail(local_path: str, file_path: str) -> Optional[str]:
    """
    Generate a JPEG thumbnail from a poster file (PDF or image) and upload it to Bunny.

    local_path: Path to the downloaded temp file (its extension determines which renderer is used).
    file_path:  Bunny storage path, used to derive the thumbnail destination:
                    posters/<environment>/<uid>/filename.ext  →  thumbnails/<environment>/<uid>/image.jpeg
                    posters/b/<env>/<jobId>/<posterId>/file   →  thumbnails/b/<env>/<jobId>/<posterId>/image.jpeg

    Returns the full thumbnail storage URL on success, None on failure.
    """
    # Strip leading slash and split into parts
    parts = file_path.lstrip("/").split("/")
    # Need at least: ["posters", "<environment>", "<uid>", "filename.ext"]
    if len(parts) < 4 or parts[0] != "posters":
        print(
            f"[status] generate_and_upload_thumbnail: unexpected file_path format '{file_path}', skipping"
        )
        return None

    # Take everything between the first segment ("posters") and the filename
    sub_path = "/".join(parts[1:-1])  # e.g. "<environment>/rpfcack1xzysi9p8yuzrt0ma"
    thumbnail_path = f"thumbnails/{sub_path}/image.jpeg"

    ext = Path(local_path).suffix.lower()
    if ext in _IMAGE_THUMBNAIL_EXTENSIONS:
        jpeg_bytes = generate_image_thumbnail_bytes(local_path)
    else:
        jpeg_bytes = generate_thumbnail_bytes(local_path)
    upload_to_bunny(thumbnail_path, jpeg_bytes)
    print(f"[status] generate_and_upload_thumbnail: uploaded thumbnail to {thumbnail_path}")

    full_thumbnail_path = f"{BUNNY_PRIVATE_STORAGE}/{thumbnail_path}"
    print(f"[status] generate_and_upload_thumbnail: full thumbnail URL {full_thumbnail_path}")

    return full_thumbnail_path


# --- DB: claim job, update status, save metadata ---------------------------ß-


def get_conn(db_url: Optional[str] = None):
    """Return a new DB connection (caller must close)."""
    url = db_url or DATABASE_URL
    print("[status] get_conn: opening database connection")
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    conn = psycopg2.connect(url, connect_timeout=10)
    print("[status] get_conn: connected")
    return conn


def fail_stuck_processing_jobs(conn, stuck_minutes: int = STUCK_PROCESSING_MINUTES) -> int:
    """
    Mark ExtractionJobs stuck in 'processing' for longer than stuck_minutes as failed.
    Returns the number of jobs updated.
    """
    error_msg = (
        f"Job stuck in processing for over {stuck_minutes} minutes; marked failed by cleanup"
    )
    print(
        f"[status] fail_stuck_processing_jobs: checking for processing jobs older than {stuck_minutes} min"
    )
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE "ExtractionJob"
            SET status = 'failed', error = %s, completed = true, updated = now()
            WHERE completed = false AND status = 'processing'
              AND updated < now() - (%s::text || ' minutes')::interval
            """,
            (error_msg, stuck_minutes),
        )
        updated = cur.rowcount
        conn.commit()
    if updated:
        print(f"[status] fail_stuck_processing_jobs: marked {updated} stuck job(s) as failed")
    return updated


def mark_job_failed(conn, job_id: str, error: str) -> None:
    print(f"[status] mark_job_failed: job_id={job_id} error={error[:200]}...")
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE "ExtractionJob"
            SET status = 'failed', error = %s, completed = true, updated = now()
            WHERE id = %s
        """,
            (error[:10000], job_id),
        )
        conn.commit()
    print(f"[status] mark_job_failed: job {job_id} marked failed")


def mark_job_completed(conn, job_id: str) -> None:
    print(f"[status] mark_job_completed: job_id={job_id}")
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE "ExtractionJob"
            SET status = 'completed', completed = true, updated = now()
            WHERE id = %s
        """,
            (job_id,),
        )
        conn.commit()
    print(f"[status] mark_job_completed: job {job_id} marked completed")


# ---------------------------------------------------------------------------
# Schema v0.2 enum constants and normalisation helpers
# ---------------------------------------------------------------------------

_IDENTIFIER_TYPE_ENUM = {
    "ARK", "arXiv", "bibcode", "DOI", "EAN13", "EISSN", "Handle",
    "IGSN", "ISBN", "ISSN", "ISTC", "LISSN", "LSID", "PMID", "RAiD",
    "PURL", "UPC", "URL", "SWHID", "URN", "w3id", "Other",
}
_RELATION_TYPE_ENUM = {
    "IsCitedBy", "Cites", "IsSupplementTo", "IsSupplementedBy",
    "IsContinuedBy", "Continues", "IsDescribedBy", "Describes",
    "HasMetadata", "IsMetadataFor", "HasVersion", "IsVersionOf",
    "IsNewVersionOf", "IsPreviousVersionOf", "IsPartOf", "HasPart",
    "IsPublishedIn", "IsReferencedBy", "References", "IsDocumentedBy",
    "Documents", "IsCompiledBy", "Compiles", "IsVariantFormOf",
    "IsOriginalFormOf", "IsIdenticalTo", "IsReviewedBy", "Reviews",
    "IsDerivedFrom", "IsSourceOf", "IsRequiredBy", "Requires",
    "IsObsoletedBy", "Obsoletes", "IsCollectedBy", "Collects",
    "IsTranslationOf", "HasTranslation", "Other",
}
_NAME_TYPE_ENUM = {"Personal", "Organizational"}

_ID_TYPE_LOOKUP = {v.lower(): v for v in _IDENTIFIER_TYPE_ENUM}
_RELATION_TYPE_LOOKUP = {v.lower(): v for v in _RELATION_TYPE_ENUM}
_NAME_TYPE_LOOKUP = {v.lower(): v for v in _NAME_TYPE_ENUM}

_ORCID_BARE_RE = re.compile(r"^\d{4}-\d{4}-\d{4}-\d{3}[\dX]$", re.IGNORECASE)

_SCHEME_CASING = {"orcid": "ORCID", "ror": "ROR", "isni": "ISNI"}
_SCHEME_PREFIX = {
    "ORCID": "https://orcid.org/",
    "ROR": "https://ror.org/",
    "ISNI": "https://isni.org/",
}
_SCHEME_URI = {
    "ORCID": "https://orcid.org",
    "ROR": "https://ror.org",
    "ISNI": "https://isni.org",
}


def _normalize_name_identifier(ni: dict) -> "dict | None":
    """Normalise a single nameIdentifiers entry. Returns None if un-renderable."""
    if not isinstance(ni, dict):
        return None
    raw_id = ni.get("nameIdentifier") or ""
    if not raw_id.strip():
        return None  # nothing to show
    ni = dict(ni)  # shallow copy — don't mutate caller's data

    raw_scheme = ni.get("nameIdentifierScheme") or ""
    scheme = _SCHEME_CASING.get(raw_scheme.lower(), raw_scheme) or raw_scheme
    if scheme:
        ni["nameIdentifierScheme"] = scheme

    prefix = _SCHEME_PREFIX.get(scheme, "")
    uri = _SCHEME_URI.get(scheme, "")

    if prefix:
        # Strip prefix to get bare ID, then validate and reconstruct
        bare = raw_id[len(prefix):] if raw_id.startswith(prefix) else raw_id
        if scheme == "ORCID":
            if _ORCID_BARE_RE.match(bare):
                ni["nameIdentifier"] = prefix + bare.upper()
            # else: malformed — leave as-is for the user to fix
        else:
            ni["nameIdentifier"] = prefix + bare

    if uri and not (ni.get("schemeURI") or "").strip():
        ni["schemeURI"] = uri

    return ni


def _normalize_affiliation(aff) -> "dict | None":
    """Normalise an affiliation item to object form. Returns None if un-renderable."""
    if isinstance(aff, str):
        if not aff.strip():
            return None
        aff = {"name": aff}
    if not isinstance(aff, dict):
        return None
    aff = dict(aff)
    name = (aff.get("name") or "").strip()
    if not name:
        return None
    aff["name"] = name

    aff_id = (aff.get("affiliationIdentifier") or "").strip()
    if aff_id and not (aff.get("affiliationIdentifierScheme") or "").strip():
        # Infer scheme from identifier URL
        if "ror.org" in aff_id:
            aff["affiliationIdentifierScheme"] = "ROR"
            if not (aff.get("schemeURI") or "").strip():
                aff["schemeURI"] = "https://ror.org"
        elif "isni.org" in aff_id:
            aff["affiliationIdentifierScheme"] = "ISNI"
            if not (aff.get("schemeURI") or "").strip():
                aff["schemeURI"] = "https://isni.org"

    return aff


def _normalize_creators(creators: list) -> list:
    """Normalise creators array per schema v0.2."""
    out = []
    for c in creators:
        if not isinstance(c, dict):
            continue
        c = dict(c)

        raw_nt = c.get("nameType") or ""
        canonical_nt = _NAME_TYPE_LOOKUP.get(raw_nt.lower())
        if canonical_nt:
            c["nameType"] = canonical_nt
        # else leave as-is — user can fix in UI

        if isinstance(c.get("nameIdentifiers"), list):
            c["nameIdentifiers"] = [
                n for n in (_normalize_name_identifier(ni) for ni in c["nameIdentifiers"])
                if n is not None
            ]

        if isinstance(c.get("affiliation"), list):
            c["affiliation"] = [
                a for a in (_normalize_affiliation(af) for af in c["affiliation"])
                if a is not None
            ]

        out.append(c)
    return out


def _normalize_identifiers(identifiers: list) -> list:
    """Normalise identifiers array per schema v0.2."""
    out = []
    for item in identifiers:
        if not isinstance(item, dict):
            continue
        has_id = bool((item.get("identifier") or "").strip())
        has_type = bool((item.get("identifierType") or "").strip())
        if not has_id and not has_type:
            continue  # nothing to show
        item = dict(item)
        raw_type = (item.get("identifierType") or "").strip()
        canonical = _ID_TYPE_LOOKUP.get(raw_type.lower())
        if canonical:
            item["identifierType"] = canonical
        # else leave as-is
        out.append(item)
    return out


def _normalize_related_identifiers(items: list) -> list:
    """Normalise relatedIdentifiers array per schema v0.2."""
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if not (item.get("relatedIdentifier") or "").strip():
            continue  # nothing to show
        item = dict(item)
        raw_id_type = (item.get("relatedIdentifierType") or "").strip()
        canonical_id_type = _ID_TYPE_LOOKUP.get(raw_id_type.lower())
        if canonical_id_type:
            item["relatedIdentifierType"] = canonical_id_type

        raw_rel_type = (item.get("relationType") or "").strip()
        canonical_rel_type = _RELATION_TYPE_LOOKUP.get(raw_rel_type.lower())
        if canonical_rel_type:
            item["relationType"] = canonical_rel_type

        out.append(item)
    return out


def _extraction_to_metadata_row(extraction: dict) -> dict:
    """
    Map extraction result (and validation defaults) to PosterMetadata columns.
    Strips internal keys and renames extraction fields to DB column names.

    Handles field name mapping between poster2json v0.1.3+ output (which uses
    canonical schema names like ``content``, ``researchField``) and the DB
    columns (which use Prisma names like ``posterContent``, ``domain``).
    """
    print("[status] _extraction_to_metadata_row: mapping extraction to metadata row")
    # Keys we never persist
    skip = {"_validation", "validation_warnings", "error", "raw"}
    row = {k: v for k, v in extraction.items() if k not in skip and not k.startswith("_")}

    # Normalise creators and identifier fields per schema v0.2
    if isinstance(row.get("creators"), list):
        row["creators"] = _normalize_creators(row["creators"])
    if isinstance(row.get("identifiers"), list):
        row["identifiers"] = _normalize_identifiers(row["identifiers"])
    if isinstance(row.get("relatedIdentifiers"), list):
        row["relatedIdentifiers"] = _normalize_related_identifiers(row["relatedIdentifiers"])

    # Ensure JSON-serializable and Prisma-compatible types
    out = {}
    for k, v in row.items():
        if v is None and k in (
            "publicationYear",
            "doi",
            "language",
            "version",
            "domain",
            "researchField",
        ):
            out[k] = None
        elif k in ("subjects",) and isinstance(v, list):
            # PosterMetadata String[] columns; keep as list for psycopg2 array binding
            out[k] = v
        elif isinstance(v, (dict, list)) and not isinstance(v, str):
            out[k] = json.dumps(v)
        else:
            out[k] = v

    # --- Field name mapping: schema → DB column names ---

    # Bug 1 fix: poster2json v0.1.3+ outputs "content", DB column is "posterContent"
    if "content" in extraction:
        content_val = extraction["content"]
        out["posterContent"] = (
            json.dumps(content_val) if isinstance(content_val, (dict, list)) else content_val
        )
    elif "posterContent" in extraction:
        content_val = extraction["posterContent"]
        out["posterContent"] = (
            json.dumps(content_val) if isinstance(content_val, (dict, list)) else content_val
        )
    out.pop("content", None)

    # Bug 2 fix: poster2json v0.1.3+ outputs "researchField", DB column is "domain"
    if "researchField" in extraction:
        out["domain"] = extraction["researchField"]
    elif "domain" in extraction:
        out["domain"] = extraction["domain"]
    out.pop("researchField", None)

    # Bug 6 fix: extract license SPDX identifier from rightsList array
    if "rightsList" in extraction and isinstance(extraction["rightsList"], list):
        for r in extraction["rightsList"]:
            if isinstance(r, dict) and r.get("rightsIdentifier"):
                out["license"] = r["rightsIdentifier"]
                break
    out.pop("rightsList", None)

    # The following are assigned by the platform at publish time, never at
    # extraction (per the Poster.json field-coverage spec). Null them so the
    # extraction worker never seeds the DB with placeholder values that skew
    # metrics or get mistaken for real, user-reviewed data:
    #   - publisher:       set to "Zenodo" on publish
    #   - version:         Zenodo deposit version ("1", then auto-incremented);
    #                      poster2json emits the placeholder "Posters.science automated"
    #   - publicationYear: set to the current year on publish
    out["publisher"] = None
    out["version"] = None
    out["publicationYear"] = None

    # if extraction has sizes or formats, convert to single string for DB
    if "sizes" in extraction and isinstance(extraction["sizes"], list):
        if len(extraction["sizes"]) > 1:
            out["size"] = json.dumps(extraction["sizes"])
        elif len(extraction["sizes"]) == 1:
            out["size"] = extraction["sizes"][0]
        else:
            out["size"] = None

    if "formats" in extraction and isinstance(extraction["formats"], list):
        if len(extraction["formats"]) > 1:
            out["format"] = json.dumps(extraction["formats"])
        elif len(extraction["formats"]) == 1:
            out["format"] = extraction["formats"][0]
        else:
            out["format"] = None

    # Bug 4 fix: flatten subjects from [{subject: "kw"}] → ["kw"]
    if "subjects" in extraction and isinstance(extraction["subjects"], list):
        flat = []
        for s in extraction["subjects"]:
            if isinstance(s, dict) and "subject" in s:
                flat.append(s["subject"])
            elif isinstance(s, str):
                flat.append(s)
        out["subjects"] = flat
    elif "subjects" not in out:
        out["subjects"] = []

    # Bug 3 fix: spread conference object into DB columns using full schema key names
    conference = extraction.get("conference")
    if isinstance(conference, dict):
        out["conferenceName"] = conference.get("conferenceName")
        out["conferenceLocation"] = conference.get("conferenceLocation")
        out["conferenceUri"] = conference.get("conferenceUri")
        out["conferenceIdentifier"] = conference.get("conferenceIdentifier")
        out["conferenceIdentifierType"] = conference.get("conferenceIdentifierType")
        out["conferenceStartDate"] = conference.get("conferenceStartDate")
        out["conferenceEndDate"] = conference.get("conferenceEndDate")
        out["conferenceAcronym"] = conference.get("conferenceAcronym")
        out["conferenceSeries"] = conference.get("conferenceSeries")
        # conferenceYear needs int conversion for DB Integer column
        cy = conference.get("conferenceYear")
        if cy is not None:
            try:
                out["conferenceYear"] = int(cy)
            except (ValueError, TypeError):
                out["conferenceYear"] = None
    out.pop("conference", None)

    # Clean up schema-only keys that have no DB column (prevent stale json.dumps values)
    for key in [
        "titles",
        "descriptions",
        "dates",
        "types",
        "ethicsApprovals",
        "alternateIdentifiers",
        "$schema",
        "prefix",
        "suffix",
        "sizes",
        "formats",
    ]:
        out.pop(key, None)

    return out


# PosterMetadata columns we can fill from extraction (match Prisma schema)
_POSTER_METADATA_COLUMNS = [
    "posterId",
    "doi",
    "identifiers",
    "creators",
    "publisher",
    "publicationYear",
    "subjects",
    "language",
    "relatedIdentifiers",
    "size",
    "format",
    "version",
    "license",
    "fundingReferences",
    "conferenceName",
    "conferenceLocation",
    "conferenceUri",
    "conferenceIdentifier",
    "conferenceIdentifierType",
    "conferenceYear",
    "conferenceStartDate",
    "conferenceEndDate",
    "conferenceAcronym",
    "conferenceSeries",
    "posterContent",
    "tableCaptions",
    "imageCaptions",
    "domain",
]

# Static upsert SQL: column names are fixed (no composition). Values are bound via %s.
# "created" and "updated" are set via now() so they are never null.
_POSTER_METADATA_UPSERT_SQL = """
    INSERT INTO "PosterMetadata" (
        "posterId", "doi", "identifiers", "creators", "publisher", "publicationYear", "subjects",
        "language", "relatedIdentifiers", "size", "format", "version", "license",
        "fundingReferences", "conferenceName", "conferenceLocation", "conferenceUri",
        "conferenceIdentifier", "conferenceIdentifierType", "conferenceYear", "conferenceStartDate",
        "conferenceEndDate", "conferenceAcronym", "conferenceSeries", "posterContent",
        "tableCaptions", "imageCaptions", "domain",
        "created", "updated"
    )
    VALUES (
        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
        %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
        now(), now()
    )
    ON CONFLICT ("posterId") DO UPDATE SET
        "doi" = EXCLUDED."doi",
        "identifiers" = EXCLUDED."identifiers",
        "creators" = EXCLUDED."creators",
        "publisher" = EXCLUDED."publisher",
        "publicationYear" = EXCLUDED."publicationYear",
        "subjects" = EXCLUDED."subjects",
        "language" = EXCLUDED."language",
        "relatedIdentifiers" = EXCLUDED."relatedIdentifiers",
        "size" = EXCLUDED."size",
        "format" = EXCLUDED."format",
        "version" = EXCLUDED."version",
        "license" = EXCLUDED."license",
        "fundingReferences" = EXCLUDED."fundingReferences",
        "conferenceName" = EXCLUDED."conferenceName",
        "conferenceLocation" = EXCLUDED."conferenceLocation",
        "conferenceUri" = EXCLUDED."conferenceUri",
        "conferenceIdentifier" = EXCLUDED."conferenceIdentifier",
        "conferenceIdentifierType" = EXCLUDED."conferenceIdentifierType",
        "conferenceYear" = EXCLUDED."conferenceYear",
        "conferenceStartDate" = EXCLUDED."conferenceStartDate",
        "conferenceEndDate" = EXCLUDED."conferenceEndDate",
        "conferenceAcronym" = EXCLUDED."conferenceAcronym",
        "conferenceSeries" = EXCLUDED."conferenceSeries",
        "posterContent" = EXCLUDED."posterContent",
        "tableCaptions" = EXCLUDED."tableCaptions",
        "imageCaptions" = EXCLUDED."imageCaptions",
        "domain" = EXCLUDED."domain",
        "updated" = now()
"""


def _title_and_description_from_extraction(extraction: dict) -> tuple[str, str]:
    """
    Derive poster title and description from extraction result.
    Returns (title, description) as non-empty strings when possible; otherwise ("", "").
    """
    title = ""
    if extraction.get("titles") and isinstance(extraction["titles"], list):
        for t in extraction["titles"]:
            if isinstance(t, dict) and t.get("title"):
                title = (t.get("title") or "").strip()
                break

    description = ""
    if extraction.get("descriptions") and isinstance(extraction["descriptions"], list):
        for d in extraction["descriptions"]:
            if (
                isinstance(d, dict)
                and d.get("description")
                and (d.get("descriptionType") or "").strip() == "Abstract"
            ):
                description = (d.get("description") or "").strip()
                break
        if not description:
            for d in extraction["descriptions"]:
                if isinstance(d, dict) and d.get("description"):
                    description = (d.get("description") or "").strip()
                    break
    # Check both new ("content") and old ("posterContent") field names
    poster_content = extraction.get("content") or extraction.get("posterContent")
    if not description and poster_content and isinstance(poster_content, dict):
        sections = poster_content.get("sections") or []
        for s in sections:
            if isinstance(s, dict):
                st = (s.get("sectionTitle") or "").strip()
                if st and "abstract" in st.lower():
                    description = (s.get("sectionContent") or "").strip()
                    break

    return (title or "", description or "")


def update_poster_title_description(conn, poster_id: int, title: str, description: str) -> None:
    """
    Update Poster.title and Poster.description for the given poster.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE "Poster"
            SET title = %s, description = %s, updated = now()
            WHERE id = %s
            """,
            (title, description, poster_id),
        )
        conn.commit()
    print(f"[status] update_poster_title_description: poster_id={poster_id}")


def update_poster_image_url(conn, poster_id: int, image_url: str) -> None:
    """
    Update Poster.imageUrl for the given poster.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE "Poster"
            SET "imageUrl" = %s, updated = now()
            WHERE id = %s
            """,
            (image_url, poster_id),
        )
        conn.commit()
    print(f"[status] update_poster_image_url: poster_id={poster_id} imageUrl={image_url}")


def complete_thumbnail_only_job(
    conn, poster_id: int, job_id: str, image_url: str
) -> None:
    """
    Write the preview URL and close the job in a single transaction.

    For a thumbnail-only job these two writes are the same fact, so they commit
    together: splitting them lets a failure in between leave a poster holding a
    good preview while its job reads as failed, which sends the user to a retry
    for work that already succeeded.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE "Poster"
            SET "imageUrl" = %s, updated = now()
            WHERE id = %s
            """,
            (image_url, poster_id),
        )
        cur.execute(
            """
            UPDATE "ExtractionJob"
            SET status = 'completed', completed = true, error = NULL, updated = now()
            WHERE id = %s
            """,
            (job_id,),
        )
        conn.commit()
    print(
        f"[status] complete_thumbnail_only_job: poster_id={poster_id} job_id={job_id} imageUrl={image_url}"
    )


# NUL and unpaired surrogates: Postgres text and jsonb refuse both
# ("\u0000 cannot be converted to text"), and one in any field fails the
# whole poster.
_SURROGATE_PAIR = re.compile("[\ud800-\udbff][\udc00-\udfff]")
_UNSTORABLE_CHARS = re.compile("[\x00\ud800-\udfff]")


def _join_surrogate_pair(match) -> str:
    high, low = match.group()
    return chr(0x10000 + ((ord(high) - 0xD800) << 10) + (ord(low) - 0xDC00))


def _clean_text(text: str) -> str:
    # A high and low surrogate in a row are one character written as UTF-16
    # (an emoji, say): join them. Only what is left over is dropped.
    text = _SURROGATE_PAIR.sub(_join_surrogate_pair, text)
    return _UNSTORABLE_CHARS.sub("", text)


def strip_unstorable_text(value):
    """Return value with NUL and unpaired surrogates removed from every string,
    at any depth of dicts and lists (keys included). Surrogate pairs become the
    character they encode. Other values are kept.

    When a cleaned key equals another key in the same dict, the key that was
    already clean keeps its value and the other is dropped with a log line,
    rather than one silently overwriting the other."""
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, dict):
        out = {}
        dirty = []
        for k, v in value.items():
            clean_key = _clean_text(k) if isinstance(k, str) else k
            if clean_key == k:
                out[k] = strip_unstorable_text(v)
            else:
                dirty.append((k, clean_key, v))
        for k, clean_key, v in dirty:
            if clean_key in out:
                log(f"strip_unstorable_text: dropped key {k!r}, it collides with {clean_key!r}")
                continue
            out[clean_key] = strip_unstorable_text(v)
        return out
    if isinstance(value, (list, tuple)):
        return [strip_unstorable_text(v) for v in value]
    return value


def save_poster_metadata(conn, poster_id: int, extraction: dict) -> None:
    """
    Upsert PosterMetadata for the given poster from validated extraction result.
    Uses a static SQL string and bound parameters only (no string composition).
    Also updates Poster.title and Poster.description from extraction.
    """
    print(f"[status] save_poster_metadata: poster_id={poster_id}")
    extraction = strip_unstorable_text(extraction)
    row = _extraction_to_metadata_row(extraction)
    row["posterId"] = poster_id

    # Build values tuple in fixed column order (all columns; missing keys → None)
    values = tuple(row.get(c) for c in _POSTER_METADATA_COLUMNS)

    with conn.cursor() as cur:
        cur.execute(_POSTER_METADATA_UPSERT_SQL, values)
        conn.commit()

    title, description = _title_and_description_from_extraction(extraction)
    update_poster_title_description(conn, poster_id, title, description)

    print(f"[status] save_poster_metadata: done for poster_id={poster_id}")


# --- Worker loop ------------------------------------------------------------


def run_one_cycle(
    extraction_lock, db_url: str, queue_class: str = "single",
    after_batch_id: Optional[str] = None, *, context: FeatureContext,
) -> Optional[dict]:
    """
    Poll DB for one job, claim it, download from Bunny, extract, save metadata.
    Uses extraction_lock to serialize with any other extractors (e.g. Flask).
    db_url and context must come from the same configured database target.
    Returns the processed job, or None if no eligible job was found.
    context comes only from the configured database target, never job input.
    """
    print("[status] run_one_cycle: starting")
    url = db_url
    if not url or not BUNNY_PRIVATE_STORAGE or not BUNNY_PRIVATE_STORAGE_KEY:
        log("Job worker: DATABASE_URL, BUNNY_PRIVATE_STORAGE, BUNNY_PRIVATE_STORAGE_KEY required")
        print("[status] run_one_cycle: missing env, aborting")
        return None

    conn = get_conn(url)
    try:
        modern = has_batch_columns(conn)
        fail_stuck_processing_jobs(conn)
        if modern:
            fail_interrupted_uploads(conn)
        job = claim_next_job(conn, queue_class, after_batch_id, modern)
        if not job:
            print("[status] run_one_cycle: no job, cycle done")
            return None

        print(f"[status] job environment={context.environment} class={queue_class}")
        job_id = job["id"]
        poster_id = job["posterId"]
        file_path = job["filePath"]
        file_name = job["fileName"]
        thumbnail_only = job.get("status") == "pending-thumbnail"

        kind = "thumbnail" if thumbnail_only else "extraction"
        log(
            f"Job worker: claimed {kind} job {job_id} (posterId={poster_id}, file={file_name})"
        )
        print(
            f"[status] run_one_cycle: processing {kind} job_id={job_id} poster_id={poster_id} file={file_name}"
        )
        print(f"[status] run_one_cycle: poster {poster_id} source file_path={file_path}")

        suffix = Path(file_name).suffix.lower() or ".bin"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp_path = tmp.name
        tmp.close()
        print(f"[status] run_one_cycle: temp file {tmp_path}")

        try:
            download_from_bunny(file_path, tmp_path)
            log(f"Job worker: downloaded to {tmp_path}")

            # Thumbnail first: it only needs the downloaded file, so a poster whose
            # extraction fails still gets a preview rather than no image at all.
            try:
                thumbnail_path = generate_and_upload_thumbnail(tmp_path, file_path)
                if thumbnail_only:
                    if not thumbnail_path:
                        raise RuntimeError(
                            f"Could not derive a thumbnail path from '{file_path}'"
                        )
                    # Metadata was written by the caller, so there is nothing to
                    # extract and no need to queue behind the GPU lock. The
                    # preview and the job close together in one transaction.
                    log(f"Job worker: thumbnail uploaded to {thumbnail_path}")
                    complete_thumbnail_only_job(
                        conn, poster_id, job_id, thumbnail_path
                    )
                    log(f"Job worker: thumbnail job {job_id} completed")
                    print(f"[status] run_one_cycle: thumbnail job {job_id} completed")
                    return job
                if thumbnail_path:
                    log(f"Job worker: thumbnail uploaded to {thumbnail_path}")
                    update_poster_image_url(conn, poster_id, thumbnail_path)
            except Exception as e:
                # A failed UPDATE leaves psycopg2 holding an aborted transaction.
                # Roll it back so extraction and the job status writes below do
                # not all fail with InFailedSqlTransaction on this connection.
                with contextlib.suppress(Exception):
                    conn.rollback()
                # The preview is the whole job for a thumbnail-only request, so
                # record the failure instead of completing a job that produced
                # nothing. The UI reads this error and offers a retry.
                if thumbnail_only:
                    mark_job_failed(conn, job_id, f"Thumbnail generation failed: {e}")
                    log(f"Job worker: thumbnail job {job_id} failed: {e}")
                    print(f"[status] run_one_cycle: thumbnail job failed: {e}")
                    return job
                log(f"Job worker: thumbnail generation failed (non-fatal): {e}")
                print(f"[status] run_one_cycle: thumbnail generation failed: {e}")

            print("[status] run_one_cycle: acquiring extraction lock")
            acquired = extraction_lock.acquire(timeout=EXTRACTION_LOCK_TIMEOUT_SECONDS)
            if not acquired:
                mark_job_failed(conn, job_id, "Could not acquire extraction lock")
                return job

            try:
                print(f"[status] run_one_cycle: calling extract_poster({tmp_path})")
                result = extract_for_environment(tmp_path, context)
                print("[status] run_one_cycle: extract_poster returned")
            finally:
                extraction_lock.release()
                print("[status] run_one_cycle: released extraction lock")

            if "error" in result:
                mark_job_failed(conn, job_id, result["error"])
                log(f"Job worker: job {job_id} failed: {result['error']}")
                return job

            print("[status] run_one_cycle: validating extraction")
            result, _ = validate_and_fix_extraction(result)
            try:
                save_poster_metadata(conn, poster_id, result)
                mark_job_completed(conn, job_id)
                log(f"Job worker: job {job_id} completed, PosterMetadata updated")
                print(f"[status] run_one_cycle: job {job_id} completed successfully")
            except Exception as e:
                conn.rollback()
                mark_job_failed(conn, job_id, f"Failed to save metadata: {e}")
                log(f"Job worker: job {job_id} failed to save metadata: {e}")
                return job

            return job

        except Exception as e:
            print(f"[status] run_one_cycle: exception {e}")
            mark_job_failed(conn, job_id, str(e))
            log(f"Job worker: job {job_id} failed: {e}")
            import traceback

            traceback.print_exc()
            return job
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
                print(f"[status] run_one_cycle: removed temp file {tmp_path}")

    finally:
        # Runs on idle cycles too, so batches finished by the upload timeout or
        # stuck-job cleanup are also emailed. Never let it affect the job.
        try:
            conn.rollback()
            notify_finished_batches(conn, context)
        except Exception as error:
            with contextlib.suppress(Exception):
                conn.rollback()
            log(f"Job worker: batch completion email sweep failed ({type(error).__name__})")
        conn.close()
        print("[status] run_one_cycle: closed DB connection")


def extract_for_environment(local_path: str, context: FeatureContext) -> dict:
    """Shared extraction entry point for environment-specific extensions.

    Add a named flag to feature_flags.KNOWN_FEATURES and branch here when a
    feature actually changes processing. Bulk admission does not change the
    extraction algorithm, and accepted jobs drain even if admission is disabled.
    Never change os.environ per job: model configuration is process-wide.
    """
    return extract_poster(local_path)


def run_worker_loop(
    extraction_lock, poll_interval: int = POLL_INTERVAL_SECONDS, db_urls: Optional[list] = None
) -> None:
    """One poster per dispatch, weighted classes, fair environments and batches."""
    targets = dict(db_urls or [])
    if not targets:
        log("Job worker: no database targets configured; worker not started")
        return
    contexts = {label: features_for_environment(label) for label in targets}
    log_startup_status(contexts)
    scheduler = QueueScheduler(
        list(targets), int(config.get_env("SINGLE_JOBS_PER_BULK") or "3")
    )

    def process(environment, queue_class, last_batch):
        try:
            return run_one_cycle(
                extraction_lock, db_url=targets[environment], queue_class=queue_class,
                after_batch_id=last_batch, context=contexts[environment],
            )
        except Exception as error:
            # Database errors can contain connection details. Log the exception
            # class and environment, not credentials or connection strings.
            log(f"Job worker: {environment} queue error ({type(error).__name__})")
            return None

    while True:
        # Consume the signal before draining, so submissions arriving during
        # extraction keep the next wait from sleeping through fresh work.
        worker_wake_event.clear()
        while scheduler.dispatch(process):
            pass
        worker_wake_event.wait(timeout=poll_interval)
