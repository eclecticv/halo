"""Shared constants and helpers."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import tldextract

ROOT = Path(os.environ.get("SAFETYNET_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("SAFETYNET_DATA", ROOT / "data"))
RAW = DATA / "raw"

# Final v1 risk vectors: five trained heads (VECTOR_SHORTLIST.md, 4 Dec 2026; VJ decisions 4 Dec 3:20 PM and 4:24 PM).
VECTORS = [
    "prompt_injection",   # hidden or visible instructions at an AI reader, incl. memory-write language
    "influence_network",  # coordinated, automated republishing network (replaces list-based "propaganda")
    "phishing",           # credentials, OAuth consent, checkout, wallet drains
    "action_lure",        # ClickFix-style commands, payload downloads, poisoned /llms.txt
    "scam_commerce",      # fake storefronts (licence fence: no ScamFerret GPL, no ScamWorld NC data)
]
CONTENT_DEFINED = ("prompt_injection", "action_lure")  # unknowable in a network_only view
ROADMAP_VECTORS = ["malware", "agent_cloaking"]  # schema-ready, not trained in v1. agent_cloaking moved here by VJ 4 Dec 4:24 PM (zero real positives after the crawl; crawl and TIME kept as a cited case study)
DROPPED_VECTORS = {"mfa_slop": "cut 4 Dec (shortlist)", "adstxt_spoofing": "dropped by VJ 4 Dec (ads.txt stays a feature)"}
RENAMED_VECTORS = {"propaganda": "influence_network"}
# Legacy five-vector keys, used only by sources.py (the raw-source normaliser) and mapped in labels_v2.py.
LEGACY_VECTORS = ["phishing", "prompt_injection", "mfa_slop", "adstxt_spoofing", "propaganda"]

# The crawl contact is read from the environment so no personal address ships in the public code.
UA = ("babel-1-research-crawler/0.1 (+https://github.com/eclecticv/halo; "
      f"open agent-safety research; contact {os.environ.get('BABEL_CRAWL_CONTACT', 'see repository')})")

_extract = tldextract.TLDExtract(cache_dir=str(DATA / ".tldcache"), suffix_list_urls=())  # bundled PSL snapshot


def today() -> str:
    return dt.date.today().isoformat()


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def clean_domain(s: str) -> str:
    s = (s or "").strip().lower().replace("[.]", ".").replace("(.)", ".")
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].split(":", 1)[0]
    return s.strip(".").removeprefix("www.")


def registrable(domain: str) -> str:
    e = _extract(domain)
    if not e.suffix:
        return domain
    return f"{e.domain}.{e.suffix}" if e.domain else domain


def stable_hash(s: str, mod: int = 10_000) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) % mod


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
