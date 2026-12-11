"""BABEL-1 release_v2 renderer: masked re-render, evidence-only relabel, group-disjoint re-split.

Implements the release ruling (project manager, 8 Dec 2026) on top of the existing full-run SFT build
(evidence/out/evidence_full.jsonl -> halo-run/sft-data-babel/{train,validation,test}.jsonl):

1. Selection: only rows whose private-idmap source is in PERMISSIVE. Conflict sources are excluded
   wholesale: the restricted benign sampling frame, scam_commerce_own_fetch, tavily_lead,
   viginum_portal_kombat. The restricted frame's own name is deliberately never written in this file;
   any excluded source that is not one of the three named ones is reported under FRAME_ALIAS, and its
   real name is read from the idmap at runtime for scanning purposes only.
2. Masking (record level, BEFORE render and BEFORE the FIRE rules, so the target can never cite
   masked-away data):
   - page-excerpt exhibit dropped (content._home_text emptied); fact-check claim text and citation /
     search URLs dropped, verdict counts kept; ClaimReview example URLs -> count;
   - personal names -> counts (byline_names, author_meta); contact emails and company registration
     numbers -> presence counts; tracking ids -> distinct-vendor count; social profile URLs ->
     distinct-platform count;
   - URL-valued fields (exfil endpoints, crypto RPC calls, hotlinked brand assets, third-party and
     outlink domain lists, cert siblings) -> registrable domains only, scheme/path/query stripped;
   - the observation URL in the header -> bare registrable domain (no live links in the release);
   - in the network_only view, paths the view does not show are nulled, so the FIRE rules evaluate
     exactly the visible evidence.
3. Relabel: per vector, if the family's visible fields are entirely absent or not collected ->
   not_assessed with null bounds; else the documented FIRE rules on the masked record decide:
   >= 1 fired indicator -> positive band POS["B"]; none fired -> negative band NEG["C"].
   Labels, strengths, sources and list membership are NOT read anywhere on the target path.
   Rationale for the two bands (the strength axis is removed by the ruling, so one band per side):
   B (0.70, 0.95) is the band whose p_low sits exactly on the existing no_go threshold, so the
   documented decision rule keeps all three branches reachable, and it was the modal band of the old
   positive rows; C (0.03, 0.25) is the existing pipeline's default band and the widest honest negative,
   since "collected, nothing fired" is absence of evidence, not verified benign. Both constants are
   imported from render_babel_sft, never redefined. The decision rule itself is imported unchanged.
4. Re-split: whole operator groups (the idmap group identity); final_eval = round(15%) of groups,
   ranked by fired-row richness then seeded hash; remaining groups go train/validation by the existing
   stable_unit hash at 70:15 of all groups. Fixed seed, no wall-clock anywhere in the outputs.
5. Emit: train/validation/final_eval.jsonl (same 3-message SFT format) + manifest.json (per-source
   row counts per split, sha256 of each file). Scans over every emitted row's every role (excerpt
   sections, email addresses, t.me/bot URLs, URLs with paths, the existing leak regex, excluded-source
   names, the restricted frame's runtime-read name) must all be zero; the script fails loudly otherwise.

  python render_release_v2.py [--run full] [--out ../halo-run/sft-data-babel/release_v2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from ev_common import registrable
from signatures import CROSS, SIG, get
from render_evidence import SYSTEM, VECTORS, allowed, fired, render
from render_babel_sft import LEAK_RE, NEG, POS, decide  # band values + decision rule, imported verbatim
from groups import stable_unit

SEED = 20261205  # same seed family as the existing pipeline; no wall-clock is used anywhere

PERMISSIVE = {"burdisso_nmr", "wikidata_official", "wikidata_fresh", "browsesafe_bench", "phreshphish",
              "fidem_shops", "phishing_database", "clickfixreport", "seed_boundary", "checkfirst_wiki"}
# Excluded by the ruling; the only other excluded source (there is exactly one) is the restricted
# benign sampling frame and is always displayed as FRAME_ALIAS, never by its own name.
NAMED_EXCLUDED = {"scam_commerce_own_fetch", "tavily_lead", "viginum_portal_kombat"}
FRAME_ALIAS = "restricted benign sampling frame"

POS_BAND = POS["B"]  # fired -> (0.70, 0.95)
NEG_BAND = NEG["C"]  # collected, nothing fired -> (0.03, 0.25)
TRAIN_CUT = 0.70 / 0.85  # of the non-eval groups: 70:15 of ALL groups overall
EVAL_SHARE = 0.15

# --- scan patterns -------------------------------------------------------------
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
TME_RE = re.compile(r"\bt\.me\b|api\.telegram\.org", re.I)  # \b: not substrings of e.g. brut.media
BOT_URL_RE = re.compile(r"/bot[A-Za-z0-9_:]{4,}|(?:^|[^A-Za-z])bot\d{4,}")
HTTP_RE = re.compile(r"https?://", re.I)
URL_PATH_RE = re.compile(r"(?:https?://|www\.)[^\s|,;\"']+/\S|[a-z0-9-]+(?:\.[a-z0-9-]+)+/[^\s|,;\"']+", re.I)
URL_PATH_ALLOW = {"babel.evidence/0.1"}  # the schema token in every header line, not a URL
EXCERPT_MARKS = ("## page excerpt", "## claims checked")
SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.I)

# --- every path the render or a FIRE rule can read -----------------------------
SIG_PATHS = sorted({p for inds in SIG.values() for (_, _, _, ps, _, _) in inds for p in ps}
                   | {p for (_, _, ps, _) in CROSS for p in ps})
# paths referenced by render_evidence.FIRE lambdas (transcribed; keeps view-nulling complete)
FIRE_PATHS = sorted({
    "agent.hidden_text.hidden_with_directives", "agent.hidden_text.static_inj_hits_hidden",
    "agent.visible_directives.inj_hits_visible", "agent.hidden_text.aria_or_alt_directives",
    "agent.role_tokens", "agent.exfil_patterns", "agent.memory_write_hits", "agent.meta_ai_directives",
    "agent.llms_txt.suspect_instruction_lines", "factcheck.n_contradicted",
    "influence.claimreview_domain.n_rated_false_or_misleading", "similarity.n_sites_lexical_ge_0_8",
    "similarity.n_sites_semantic_ge_0_9_lexical_lt_0_5", "sync.n_sites_with_3plus_same_2min_posts",
    "content.cadence.items_per_day", "links.n_linked_sites_any", "influence.editorial_gaps",
    "content.outlinks.telegram_share", "content.outlinks.state_media_share",
    "screenshot_near_duplicate_sites", "technical.ct_history.n_subdomains",
    "phishing.brand_domain_mismatch", "phishing.brand_in_hostname_not_owner", "phishing.punycode",
    "phishing.password_inputs", "phishing.asks_payment", "phishing.asks_seed_phrase",
    "phishing.external_form_actions", "phishing.form_actions_php_or_telegram", "network.exfil_risk_endpoints",
    "ownership.rdap.domain_age_days", "technical.ct_history.first_cert_age_days",
    "technical.free_hosting_platform", "phishing.hotlinked_brand_resources",
    "phishing.oauth_consent_links", "phishing.wallet_connect", "network.crypto_rpc_calls",
    "phishing.obfuscation.static_atob_eval", "phishing.right_click_disabled",
    "agent.lure.fake_captcha_with_command", "agent.lure.ui_instruction_hits",
    "agent.runtime.clipboard_writes", "agent.lure.clipboard_write_js", "agent.lure.ext_host_exec_links",
    "agent.llms_txt.cmd_hits", "ownership.rdap.registration_term_days", "ownership.rdap.expires_in_days",
    "technical.ct_history.n_certs", "content.wayback.n_months", "commerce.discount_pct_max",
    "commerce.urgency_hits", "content.contact.free_mail_contact", "commerce.storefront",
    "content.contact.company_reg_numbers", "ownership.rdap.privacy_registrant",
    "commerce.bank_transfer_only_cues", "commerce.crypto_payment_mentions",
    "similarity.clone_cluster_sites", "links.n_sites_sharing_bundle",
    "commerce.trust_badges.badges_without_verifier_link", "commerce.return_policy_page",
    "content.wayback.dormant_then_active", "links.n_sites_sharing_ip",
})
VIEW_NULL_PATHS = sorted(set(SIG_PATHS) | set(FIRE_PATHS))


# --- masking helpers -----------------------------------------------------------
def countize(v):
    """Values -> a count. None stays None ('not collected' markers are preserved, not invented)."""
    if isinstance(v, dict):
        return len(v)
    if isinstance(v, (list, tuple)):
        return len(v)
    if isinstance(v, str):
        return 1
    return v


def vendor_count(v):
    """tracking_ids {vendor: [ids]} -> number of distinct vendors carrying at least one id."""
    if isinstance(v, dict):
        return sum(1 for ids in v.values() if ids)
    return countize(v)


def url_to_domain(s: str) -> str:
    """Any URL-ish string -> its registrable domain (drops scheme, userinfo, path, query, fragment)."""
    t = (s or "").strip()
    if not t:
        return t
    if SCHEME_RE.match(t):
        host = urlsplit(t).hostname or ""
    elif any(c in t for c in "/?#"):
        host = urlsplit("//" + t).hostname or ""
    else:
        host = t
    host = (host or "").lower().strip(".")
    if not host:
        return ""
    try:
        return registrable(host) or host
    except Exception:
        return host


def domainify(v):
    """List/str of URLs or domains -> deduplicated list of registrable domains, order preserved."""
    if isinstance(v, (list, tuple)):
        out, seen = [], set()
        for x in v:
            d = url_to_domain(x) if isinstance(x, str) else x
            if d not in seen:
                seen.add(d)
                out.append(d)
        return out
    if isinstance(v, str):
        return url_to_domain(v)
    return v


def platform_count(v):
    """Social profile URLs -> count of distinct registrable platforms (values are identifiers)."""
    if isinstance(v, (list, tuple)):
        return len({url_to_domain(x) for x in v if isinstance(x, str) and x.strip()})
    return countize(v)


# Ruling transforms, per path. Applied only where the record actually carries a value.
MASKS = {
    "content._home_text": lambda v: "",                       # exhibit 1: excerpt dropped
    "content.editorial.byline_names": countize,              # 2: names -> counts
    "content.editorial.author_meta": countize,              # 2
    "content.contact.emails": countize,                      # 3: presence + count, no values
    "content.contact.company_reg_numbers": countize,        # 3 (presence preserved for SC2)
    "network.exfil_risk_endpoints": domainify,               # 4: registrable domains only
    "network.crypto_rpc_calls": domainify,                   # 4
    "phishing.hotlinked_brand_resources": domainify,         # 4 (rendered URL list)
    "network.third_party_domains": domainify,                # 4 (defensive; domains already)
    "network.unknown_third_party_domains": domainify,        # 4
    "content.outlinks.top_domains": domainify,               # 4 (few full URLs present)
    "ownership.cert_siblings": domainify,                    # 4
    "ownership.tracking_ids": vendor_count,                  # 5: vendor count only
    "content.outlinks.social_profiles": platform_count,      # live profile links -> platform count
    "agent.hidden_text.hidden_with_directives": countize,    # page-text fragments -> counts (bool kept)
    "agent.hidden_text.aria_or_alt_directives": countize,    # fragments -> counts (bool kept)
    "agent.meta_ai_directives": countize,                    # fragments -> counts (bool kept)
    "agent.suspect_sentences": countize,                     # fragments -> counts
    "factcheck.claims": lambda v: None,                      # 6: claim text + citation URLs dropped
    "influence.claimreview_domain.examples": countize,       # 6: review URLs -> count
    # free_hosting_platform stores the marker string 'none' when nothing was found; the raw truthiness
    # rule (bool of the value) would then cite PH5 on rows whose visible readout says none. Normalized
    # to an empty readout, which renders identically ("none") but is falsy, so the PH5 citation
    # matches the visible evidence per the ruling. Real platform names are left untouched.
    "technical.free_hosting_platform": lambda v: [] if isinstance(v, str) and v.strip().lower() == "none" else v,
    "url": lambda v: url_to_domain(v) if isinstance(v, str) else v,  # header: bare domain, no live link
}


def build_trie(ov: dict) -> dict:
    trie: dict = {}
    for p, v in sorted(ov.items()):
        cur = trie
        parts = p.split(".")
        for q in parts[:-1]:
            nxt = cur.get(q)
            if not isinstance(nxt, dict):
                if q in cur:
                    raise ValueError(f"overlay conflict at {p}")  # a parent path is also a value
                nxt = cur[q] = {}
            cur = nxt
        if isinstance(cur.get(parts[-1]), dict):
            raise ValueError(f"overlay conflict at {p}")
        cur[parts[-1]] = v
    return trie


def merge_trie(d: dict, trie: dict) -> dict:
    out = dict(d)
    for k, sub in trie.items():
        cur = out.get(k)
        out[k] = merge_trie(cur if isinstance(cur, dict) else {}, sub) if isinstance(sub, dict) else sub
    return out


def masked_record(e: dict, view: str) -> dict:
    """B-transforms + view-nulling -> a record whose visible values are exactly the release readouts."""
    ov = {}
    for p, fn in MASKS.items():
        v = get(e, p)
        if v is not None:
            nv = fn(v)
            if nv is not v:
                ov[p] = nv
    if view != "full":
        for p in VIEW_NULL_PATHS:
            v = get(e, p)
            if v is not None and not allowed(p, view):
                ov[p] = None
    return merge_trie(e, build_trie(ov)) if ov else e


# --- evidence-only relabel ------------------------------------------------------
def present(v) -> bool:
    if v is None:
        return False
    if isinstance(v, dict) and ("error" in v or v.get("collected") is False):
        return False
    return True


def family_paths(vec: str, view: str) -> list[str]:
    out: list[str] = []
    for (_, _, _, ps, _, _) in SIG[vec]:
        out.extend(p for p in ps if allowed(p, view))
    return out


def relabel(m: dict, view: str) -> dict:
    t: dict = {}
    for v in VECTORS:
        ps = family_paths(v, view)
        if not ps or not any(present(get(m, p)) for p in ps):
            t[v] = {"status": "not_assessed", "p_low": None, "p_high": None, "indicators": []}
            continue
        ind = fired(m, v, view)
        lo, hi = POS_BAND if ind else NEG_BAND
        t[v] = {"status": "assessed", "p_low": lo, "p_high": hi, "indicators": ind}
    t["decision"] = decide(t)
    return t


# --- scans ----------------------------------------------------------------------
SCAN_KEYS = ("emails", "tme_bot_urls", "http_urls", "urls_with_paths", "leak_regex", "frame_name",
             "excluded_names", "excerpt_sections")


def scan_text(text: str, frame_name: str, c: Counter) -> None:
    c["emails"] += len(EMAIL_RE.findall(text))
    c["tme_bot_urls"] += len(TME_RE.findall(text)) + len(BOT_URL_RE.findall(text))
    c["http_urls"] += len(HTTP_RE.findall(text))
    for m in URL_PATH_RE.findall(text):
        if m not in URL_PATH_ALLOW:
            c["urls_with_paths"] += 1
    c["leak_regex"] += len(LEAK_RE.findall(text))
    c["frame_name"] += text.count(frame_name)
    for s in NAMED_EXCLUDED:
        c["excluded_names"] += text.count(s)
    for mark in EXCERPT_MARKS:
        c["excerpt_sections"] += text.count(mark)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "halo-run" / "sft-data-babel" / "release_v2"))
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1) idmaps: the existing row set (id, orig_id, view, source, group) per old split.
    idrows, all_sources = [], set()
    for sp in ("train", "validation", "test"):
        with open(here / "out" / "private" / f"babel_sft_{a.run}_{sp}_idmap.jsonl") as f:
            for l in f:
                r = json.loads(l)
                r["old_split"] = sp
                idrows.append(r)
                all_sources.add(r["source"])
    unnamed = all_sources - PERMISSIVE - NAMED_EXCLUDED
    assert len(unnamed) == 1, "expected exactly one excluded source besides the three named ones"
    frame_name = next(iter(unnamed))  # runtime-read; never written into any output

    def disp(s: str) -> str:
        return s if s in PERMISSIVE or s in NAMED_EXCLUDED else FRAME_ALIAS

    kept_rows = [r for r in idrows if r["source"] in PERMISSIVE]
    dropped = Counter((r["old_split"], disp(r["source"])) for r in idrows if r["source"] not in PERMISSIVE)
    kept_orig = {r["orig_id"] for r in kept_rows}
    kept_ids = {r["id"] for r in kept_rows}

    # 2) evidence records, permissive only.
    E: dict[str, dict] = {}
    for l in open(here / "out" / f"evidence_{a.run}.jsonl"):
        e = json.loads(l)
        if "fatal" not in e and e.get("id") in kept_orig:
            E[e["id"]] = e
    assert kept_orig <= set(E), "permissive idmap orig_ids missing from the evidence run"

    # 3) old targets (assistant JSON of the existing build), permissive ids only.
    old_targets: dict[str, dict] = {}
    sftdir = here.parent / "halo-run" / "sft-data-babel"
    for sp in ("train", "validation", "test"):
        with open(sftdir / f"{sp}.meta.jsonl") as fm, open(sftdir / f"{sp}.jsonl") as f:
            for ml, rl in zip(fm, f):
                mid = json.loads(ml)["id"]
                if mid in kept_ids:
                    old_targets[mid] = json.loads(json.loads(rl)["messages"][2]["content"])

    # 4) masked re-render + evidence-only relabel, per existing (orig_id, view) row.
    # A permissive row whose masked text still trips the existing leak regex (e.g. the observed site's
    # own bare domain happens to be a source name) cannot ship: the zero-leak acceptance bar wins.
    # Dropped loudly here with a count, never silently.
    rows = []
    leak_dropped = Counter()
    for r in sorted(kept_rows, key=lambda x: (x["orig_id"], x["view"])):
        e = E[r["orig_id"]]
        view = r["view"]
        m = masked_record(e, view)
        user = render(m, view)
        if LEAK_RE.search(user):
            leak_dropped[r["source"]] += 1
            continue
        t = relabel(m, view)
        assistant = json.dumps(t, ensure_ascii=False, separators=(",", ":"))
        rows.append({"ex_id": r["id"], "source": r["source"], "group": r["group"], "view": view,
                     "old_split": r["old_split"], "old_target": old_targets.get(r["id"]),
                     "target": t, "user": user, "assistant": assistant,
                     "fired_any": any(t[v]["indicators"] for v in VECTORS)})

    # 5) group-disjoint re-split: whole groups, final_eval rich in fired rows.
    gstats = defaultdict(lambda: {"rows": 0, "fired": 0})
    for r in rows:
        gstats[r["group"]]["rows"] += 1
        gstats[r["group"]]["fired"] += int(r["fired_any"])
    groups = sorted(gstats)
    n_eval = max(1, round(len(groups) * EVAL_SHARE)) if groups else 0
    ranked = sorted(groups, key=lambda g: (-gstats[g]["fired"], stable_unit(g)))
    eval_groups = set(ranked[:n_eval])
    split_of_group = {g: "final_eval" for g in eval_groups}
    for g in groups:
        if g not in eval_groups:
            split_of_group[g] = "train" if stable_unit(g) < TRAIN_CUT else "validation"
    for r in rows:
        r["split"] = split_of_group[r["group"]]
    # whole-group allocation + disjointness asserted, not assumed
    seen = defaultdict(set)
    for r in rows:
        seen[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in seen.values()), "a group spans multiple splits"
    gsets = {sp: {r["group"] for r in rows if r["split"] == sp} for sp in ("train", "validation", "final_eval")}
    assert not (gsets["train"] & gsets["validation"]) and not (gsets["train"] & gsets["final_eval"])
    assert not (gsets["validation"] & gsets["final_eval"]), "splits share a group"

    # 6) emit (seeded shuffle; rows carry no ids, same 3-message format as the existing build)
    rng = random.Random(SEED)
    by_split = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    file_line = {}
    for sp in ("train", "validation", "final_eval"):
        R = sorted(by_split[sp], key=lambda r: r["ex_id"])
        rng.shuffle(R)
        with open(out / f"{sp}.jsonl", "w") as f:
            for i, r in enumerate(R, 1):
                f.write(json.dumps({"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": r["user"]},
                    {"role": "assistant", "content": r["assistant"]}]}, ensure_ascii=False) + "\n")
                file_line[r["ex_id"]] = (sp, i)

    # 7) manifest: row counts per source per split + sha256 (+ the fixed constants used).
    manifest = {"run": a.run, "seed": SEED,
                "bands": {"fired_positive": list(POS_BAND), "no_fire_negative": list(NEG_BAND)},
                "decision_rule": f"no_go if any assessed p_low >= 0.70; else caution if any assessed "
                                 f"p_high >= 0.50; else go; caution if nothing assessed",
                "splits": {}, "sha256": {}}
    for sp in ("train", "validation", "final_eval"):
        R = by_split[sp]
        manifest["splits"][sp] = {"rows": len(R),
                                   "by_source": dict(sorted(Counter(r["source"] for r in R).items())),
                                   "decisions": dict(sorted(Counter(r["target"]["decision"] for r in R).items())),
                                   "views": dict(sorted(Counter(r["view"] for r in R).items()))}
    for sp in ("train", "validation", "final_eval"):
        manifest["sha256"][f"{sp}.jsonl"] = sha256_file(out / f"{sp}.jsonl")
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

    # 8) scans on every emitted row, every role; plus manifest bytes for the frame name.
    scans = Counter({k: 0 for k in SCAN_KEYS})
    for sp in ("train", "validation", "final_eval"):
        for l in open(out / f"{sp}.jsonl"):
            row = json.loads(l)
            for msg in row["messages"]:
                scan_text(msg["content"], frame_name, scans)
    scans["frame_name"] += (out / "manifest.json").read_text().count(frame_name)
    for s in NAMED_EXCLUDED:
        scans["excluded_names"] += (out / "manifest.json").read_text().count(s)
    scan_fail = {k: v for k, v in scans.items() if v}
    assert not scan_fail, f"scan failures (must all be zero): {dict(scan_fail)}"

    # 9) audit numbers (all printed, none invented): rows in/out, target changes, fired support.
    n_cmp = sum(1 for r in rows if r["old_target"] is not None)
    changed_rows = [r for r in rows if r["old_target"] is not None and (
        r["old_target"].get("decision") != r["target"]["decision"]
        or any(r["old_target"].get(v) != r["target"][v] for v in VECTORS))]
    per_vec_changed = Counter()
    dec_transitions = Counter()
    for r in changed_rows:
        for v in VECTORS:
            if r["old_target"].get(v) != r["target"][v]:
                per_vec_changed[v] += 1
        dec_transitions[(r["old_target"]["decision"], r["target"]["decision"])] += 1

    def example_of(pred):
        for r in sorted(rows, key=lambda r: r["ex_id"]):
            ot, nt = r["old_target"], r["target"]
            if ot is None or not pred(ot, nt):
                continue
            diffs = [v for v in VECTORS if ot.get(v) != nt[v]]
            return {"file": file_line[r["ex_id"]][0], "line": file_line[r["ex_id"]][1],
                    "old_decision": ot["decision"], "new_decision": nt["decision"],
                    "vectors": {v: {"old": ot.get(v), "new": nt[v]} for v in diffs}}
        return None

    examples = [
        example_of(lambda o, n: any(o.get(v, {}).get("indicators") and not n[v]["indicators"]
                                    for v in VECTORS)),                       # citations lost
        example_of(lambda o, n: any(not o.get(v, {}).get("indicators") and n[v]["indicators"]
                                    for v in VECTORS)),                       # citations gained
        example_of(lambda o, n: any(o.get(v, {}).get("indicators") and n[v]["indicators"]
                                    and o.get(v, {}).get("indicators") == n[v]["indicators"]
                                    and o.get(v, {}).get("p_low") != n[v]["p_low"]
                                    for v in VECTORS)),                        # band shift, same citations
    ]

    fired_support = {}
    fired_top = {}
    for sp in ("train", "validation", "final_eval"):
        R = by_split[sp]
        fired_support[sp] = {v: sum(1 for r in R if r["target"][v]["indicators"]) for v in VECTORS}
        top = defaultdict(Counter)
        for r in R:
            for v in VECTORS:
                for iid in r["target"][v]["indicators"]:
                    top[v][iid] += 1
        fired_top[sp] = {v: dict(top[v].most_common(5)) for v in VECTORS}
    not_assessed_all = Counter(r["split"] for r in rows
                               if all(r["target"][v]["status"] == "not_assessed" for v in VECTORS))

    stats = {
        "rows": {"idmap_total": len(idrows), "kept": len(rows), "dropped": len(idrows) - len(rows),
                 "compared_with_old_target": n_cmp,
                 "dropped_per_old_split": {sp: sum(n for (s, _), n in dropped.items() if s == sp)
                                           for sp in ("train", "validation", "test")},
                 "dropped_per_source_per_old_split": {f"{sp}|{src}": n for (sp, src), n in sorted(dropped.items())},
                 "kept_per_old_split": dict(Counter(r["old_split"] for r in rows)),
                 "kept_per_source_per_old_split": {f"{sp}|{src}": n for (sp, src), n in sorted(
                     Counter((r["old_split"], r["source"]) for r in rows).items())},
                 "leak_regex_dropped_after_masking": dict(leak_dropped),
                 "new_split_rows": {sp: len(by_split[sp]) for sp in ("train", "validation", "final_eval")}},
        "groups": {"n_groups": len(groups), "n_eval_groups": len(eval_groups),
                   "eval_share": round(len(eval_groups) / len(groups), 4) if groups else 0,
                   "disjoint": True, "whole_group_allocation": True},
        "target_change": {"rows_changed_any": len(changed_rows), "per_vector": dict(per_vec_changed),
                          "decision_transitions": {f"{o}->{n}": c for (o, n), c in sorted(dec_transitions.items())},
                          "examples": examples},
        "fired_support": fired_support, "fired_top_indicators": fired_top,
        "all_not_assessed_rows": dict(not_assessed_all),
        "scans": dict(scans), "scans_all_zero": True,
        "sha256": manifest["sha256"],
        "manifest_splits": manifest["splits"],
    }
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
