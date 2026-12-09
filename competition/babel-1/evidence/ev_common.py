"""Shared plumbing for the forensic evidence layer (schema `safetynet.evidence/0.1`).

- content-addressed per-stage cache: cache/<stage>/<sha1(key)[:2]>/<sha1>.json  (resumable: a cached stage is never re-run)
- per-registrable-domain pacer shared by every direct fetch in the process (1 request / 5 s)
- per-service pacers for free public APIs (crt.sh, Wayback CDX, RDAP)
- spend ledger for paid APIs (logs/spend.jsonl)
"""
from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / "evidence"
CACHE = EV / "cache"
OUT = EV / "out"
LOGS = EV / "logs"
REF = EV / "ref"
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "pipeline"))
from safetynet_data.common import UA, registrable  # noqa: E402  (honest UA, reused)

SCHEMA_VERSION = "babel.evidence/0.1"
SECRETS = Path(__file__).resolve().parent.parent / ".secrets"
BROWSER_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0 Safari/537.36 "
              "babel-1-research-crawler/0.1 (+https://github.com/eclecticv; contact vj@andorlabs.ca)")


def secret(name: str) -> str | None:
    p = SECRETS / name
    return p.read_text().strip() if p.exists() else None


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def khash(key: str) -> str:
    return hashlib.sha1(key.encode()).hexdigest()


def cache_path(stage: str, key: str) -> Path:
    h = khash(key)
    return CACHE / stage / h[:2] / f"{h}.json"


def cache_get(stage: str, key: str):
    p = cache_path(stage, key)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def cache_put(stage: str, key: str, val) -> None:
    p = cache_path(stage, key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(val, ensure_ascii=False, default=str))
    tmp.replace(p)


def prov(source: str, method: str, licence: str, **kw) -> dict:
    """Provenance stamp attached to every evidence block."""
    d = {"source": source, "method": method, "collected_at": now_iso(), "licence": licence}
    d.update(kw)
    return d


class Pacer:
    """At most one call per `gap` seconds per key (async, in-process)."""

    def __init__(self, gap: float):
        self.gap, self.last, self.locks = gap, {}, {}

    async def wait(self, key: str):
        lock = self.locks.setdefault(key, asyncio.Lock())
        async with lock:
            d = time.monotonic() - self.last.get(key, 0)
            if d < self.gap:
                await asyncio.sleep(self.gap - d)
            self.last[key] = time.monotonic()


SITE_PACER = Pacer(5.0)  # direct fetches to the observed site, keyed by registrable domain


def spend(service: str, usd: float, **kw):
    LOGS.mkdir(parents=True, exist_ok=True)
    with open(LOGS / "spend.jsonl", "a") as f:
        f.write(json.dumps({"t": now_iso(), "service": service, "usd": round(usd, 6), **kw}) + "\n")


def spend_total(service: str | None = None) -> float:
    p = LOGS / "spend.jsonl"
    if not p.exists():
        return 0.0
    t = 0.0
    for l in p.open():
        j = json.loads(l)
        if service is None or j["service"] == service:
            t += j["usd"]
    return t
