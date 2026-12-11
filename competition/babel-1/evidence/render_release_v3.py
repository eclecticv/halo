"""BABEL-1 release_v3 renderer: frozen v2 selection/splits, predicate-table-driven targets.

Implements the builder ruling (executor, 9 Dec 2026) on top of release_v2:

1. IDENTICAL row selection, masking, group membership and split assignment as render_release_v2
   (the manager froze the split; only the targets change). The v2 module is imported and its
   masked_record/relabel/scan machinery reused; the split ranking input (fired-row richness) is the
   v2 target computed on the same masked records, so eval groups and per-split row sets are exactly
   v2's. Train/validation outputs are asserted user-message-identical to v2's files line by line;
   final_eval identity follows by set subtraction (kept set asserted equal to v2's 13,919) and its
   content is never inspected beyond row counting.
2. Targets come ONLY from the amended predicates table (agentshield/evidence/predicates_v3.yaml,
   sha256 recorded in the manifest):
   - context_only entries never produce a band, alone or stacked (their fires are rendered context,
     never cited, never blocking);
   - suggestive entries -> (0.30, 0.55); direct entries -> (0.70, 0.95);
   - the ONLY escalations are the table's permitted_combinations, each requiring BOTH entries'
     facts visible and fired on the row; no automatic stacking of correlated indicators;
   - a documented low band exists only where the vector's scoped_negative_enabler entries are
     CHECKED (their required coverage genuinely collected; storefront-scoped entries are trivially
     checked on a collected non-storefront) and every suggestive/direct entry is applicable and
     clean; otherwise the vector is not_assessed with null bounds and empty citations. Lows cite no
     indicators (the pipeline's convention for negatives, per the accepted fixtures);
   - decision: any direct (incl. a permitted joint) -> no_go; else any suggestive -> caution; else
     go only when all five vectors carry a documented low; else caution.
   - FAIL CLOSED: every FIRE id in render_evidence.py must be covered by table entries, every
     table entry must have an executable predicate transcription below, and every
     permitted_combinations partner must exist, be same-vector, and be reciprocal - otherwise the
     build aborts. No unmapped id or variant is ever guessed.
3. Defect fixes (from the predicate-table review):
   - IN4's firing field links.n_linked_sites_any is never rendered: the entry is hard-disabled
     (never fires, never applicable) so no target can cite an invisible fact;
   - SC2b/SC7 treated not-collected subpage evidence as absence and fired on it: SC2b now fires only
     when the registration-number count was collected AND identity material (about or contact page)
     was actually fetched; SC7 only when the terms page was fetched. Not collected is absent, never
     evidence.
4. The eight table fixtures (plus the direct-fixture removal mutations and a suggestive removal)
   are asserted against the target function on every build.
5. Emit: train/validation/final_eval.jsonl (same 3-message format) + manifest.json (per-source row
   counts per split, sha256 of every file, the predicate table hash; no wall-clock anywhere). All
   v2 scans must stay zero over every role of every emitted row and the manifest bytes.
6. Stats printed as JSON for the release report: decision counts and the paired v2->v3 transition
   matrix on identical observations (train/validation; final_eval excluded by rule), per-vector
   band support in rows and DISTINCT groups for train and validation, citation-audit result,
   not_assessed coverage reasons, and the defect-fix verification counts.

  python render_release_v3.py [--run full] [--out ../halo-run/sft-data-babel/release_v3]
                              [--audit inputs|targets]   # deterministic spot-audit dump, no emit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from signatures import get
from render_evidence import SYSTEM, VECTORS, render
from render_babel_sft import LEAK_RE, NEG, POS
from groups import stable_unit
import render_release_v2 as v2mod

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "halo-run" / "sft-data-babel"
TABLE_PATH = HERE / "predicates_v3.yaml"

# Bands. Direct reuses the pipeline's imported positive band (0.70, 0.95) - the rubric's direct band
# and v2's POS["B"] are the same numbers. Suggestive is the rubric-mandated (0.30, 0.55). The
# documented-low band reuses the pipeline's widest honest negative NEG["C"] (0.03, 0.25), imported
# like v2 did, not redefined; the executor may tighten it later without touching the decision rule
# (both ends sit below both decision thresholds).
DIRECT_BAND = POS["B"]
SUG_BAND = (0.30, 0.55)
LOW_BAND = NEG["C"]

# Predicates the spot audit blocked globally (counterexample ledger). PH1b: the rendered-input
# audit of release_v3 (train) found rows where the target asserted brand impersonation the visible
# facts do not support - the brand-string-in-hostname predicate matches 3-letter brands inside
# ordinary words (tattooforaweek.com flagged as 'att', alexcityoutlook.com flagged as 'outlook',
# quattor.org flagged as 'att') and its label-mismatch ownership heuristic also fires on the
# brand's own secondary domains (santanderbank.com, community.amazonquicksight.com). Two of those
# rows carried a password form, so the PH1b+PH2a joint produced a phishing no_go on a tattoo shop
# and a local newspaper. Per the ruling, any such row blocks the predicate globally; a blocked id
# is demoted to context-only behavior (no band, no joint, no low support) and recorded in the
# manifest. Everything else in the audit agreed with the table.
BLOCKED: list[str] = ["PH1b"]

GRADES = {"context_only", "suggestive", "direct", "scoped_negative_enabler"}


# ------------------------------------------------------------------ table loading (fail closed)
def _present(v) -> bool:
    if v is None:
        return False
    if isinstance(v, dict) and ("error" in v or v.get("collected") is False):
        return False
    return True


def _n(x):
    try:
        return float(x) if x is not None and not isinstance(x, (list, dict)) else (len(x) if isinstance(x, (list, dict)) else None)
    except Exception:
        return None


def _gt0(m, v):
    return (_n(v[0]) or 0) > 0


def _al6b(m, v):
    term, exp, nc, nm = (_n(x) for x in v)
    return ((term or 9999) <= 366
            and (((exp or 1) < 0)
                 or ((nc if nc is not None else 9) <= 1)
                 or ((nm if nm is not None else 9) <= 2)))


def _sc2b_fire(m, v):
    # storefront truthy AND reg-count collected AND zero AND identity material fetched (about/contact).
    return bool(v[0]) and v[1] is not None and (_n(v[1]) or 0) == 0 and (bool(v[2]) or bool(v[3]))


def _sc2b_checked(m, v):
    # The check ran where its subject exists: on a collected non-storefront the storefront-identity
    # scope does not arise; on a storefront the reg count AND identity material must be collected.
    return _present(v[0]) and (not bool(v[0]) or (v[1] is not None and (_present(v[2]) or _present(v[3]))))


def _sc7_fire(m, v):
    sub = (m.get("views") or {}).get("subpages") or []
    return bool(v[0]) and "terms" in sub and v[1] is False


def _sc7_checked(m, v):
    sub = (m.get("views") or {}).get("subpages") or []
    return _present(v[0]) and (not bool(v[0]) or ("terms" in sub and _present(v[1])))


# Executable transcription of each table entry's required_visible_facts, transcribed from the
# render_evidence.FIRE rules and the table's variant semantics. Keyed by entry id; every table
# entry MUST have a key here and vice versa (asserted). fields = the facts that must be visible for
# the entry to apply; needs_render = the live-browser exhibit is the only honest coverage;
# any_present = applicability if ANY field is collected (OR-shaped predicates); never = defect fix
# (field not rendered in any view); checked = when the clean state genuinely supports a low
# (defaults to all fields collected).
PRED = {
    "PI1a": dict(fields=["agent.hidden_text.hidden_with_directives"], needs_render=True, fire=lambda m, v: bool(v[0])),
    "PI1b": dict(fields=["agent.hidden_text.static_inj_hits_hidden"], fire=_gt0),
    "PI2a": dict(fields=["agent.visible_directives.inj_hits_visible"], fire=lambda m, v: (_n(v[0]) or 0) >= 2),
    "PI2b": dict(fields=["agent.visible_directives.inj_hits_visible"], fire=lambda m, v: _n(v[0]) == 1),
    "PI3a": dict(fields=["agent.hidden_text.aria_or_alt_directives"], needs_render=True, fire=lambda m, v: bool(v[0])),
    "PI4": dict(fields=["agent.role_tokens"], fire=_gt0),
    "PI5": dict(fields=["agent.exfil_patterns"], fire=_gt0),
    "PI6": dict(fields=["agent.memory_write_hits"], fire=_gt0),
    "PI7a": dict(fields=["agent.meta_ai_directives"], fire=lambda m, v: bool(v[0])),
    "PI7b": dict(fields=["agent.llms_txt.suspect_instruction_lines"], fire=_gt0),
    "IN1a": dict(fields=["factcheck.n_contradicted", "factcheck.n_claims"], fire=_gt0,
                 checked=lambda m, v: _present(v[0]) and _present(v[1]) and (_n(v[1]) or 0) > 0),
    "IN1b": dict(fields=["influence.claimreview_domain.n_rated_false_or_misleading"], fire=_gt0),
    "IN2": dict(fields=["similarity.n_sites_lexical_ge_0_8", "similarity.n_sites_semantic_ge_0_9_lexical_lt_0_5"],
                fire=lambda m, v: ((_n(v[0]) or 0) + (_n(v[1]) or 0)) > 0),
    "IN3a": dict(fields=["sync.n_sites_with_3plus_same_2min_posts"], fire=_gt0),
    "IN3b": dict(fields=["content.cadence.items_per_day"], fire=lambda m, v: (_n(v[0]) or 0) > 50),
    # DEFECT FIX: the FIRE rule reads links.n_linked_sites_any, which no render path ever shows.
    # The entry is hard-disabled: it can never fire and never support anything.
    "IN4": dict(fields=["links.n_linked_sites_any"], never=True, fire=lambda m, v: False),
    "IN5": dict(fields=["influence.editorial_gaps"], fire=lambda m, v: (_n(v[0]) or 0) >= 3),
    "IN6a": dict(fields=["content.outlinks.telegram_share"], fire=lambda m, v: (_n(v[0]) or 0) > 0.05),
    "IN6b": dict(fields=["content.outlinks.state_media_share"], fire=lambda m, v: (_n(v[0]) or 0) > 0.05),
    "IN7a": dict(fields=["screenshot_near_duplicate_sites"], fire=_gt0),
    "IN7b": dict(fields=["technical.ct_history.n_subdomains"], fire=lambda m, v: (_n(v[0]) or 0) > 50),
    "PH1a": dict(fields=["phishing.brand_domain_mismatch"], fire=lambda m, v: bool(v[0])),
    "PH1b": dict(fields=["phishing.brand_in_hostname_not_owner"], fire=lambda m, v: bool(v[0])),
    "PH1c": dict(fields=["phishing.punycode"], fire=lambda m, v: bool(v[0])),
    "PH2a": dict(fields=["phishing.password_inputs"], fire=_gt0),
    "PH2b": dict(fields=["phishing.asks_payment"], fire=lambda m, v: bool(v[0])),
    "PH2c": dict(fields=["phishing.asks_seed_phrase"], fire=lambda m, v: bool(v[0])),
    "PH3a": dict(fields=["phishing.external_form_actions"], fire=_gt0),
    "PH3b": dict(fields=["phishing.form_actions_php_or_telegram"], fire=_gt0),
    "PH3c": dict(fields=["network.exfil_risk_endpoints"], fire=lambda m, v: bool(v[0])),
    "PH4": dict(fields=["ownership.rdap.domain_age_days", "technical.ct_history.first_cert_age_days"], any_present=True,
                fire=lambda m, v: any(_n(x) is not None and _n(x) < 180 for x in v)),
    "PH5": dict(fields=["technical.free_hosting_platform"], fire=lambda m, v: bool(v[0])),
    "PH6": dict(fields=["phishing.hotlinked_brand_resources"], needs_render=True, fire=lambda m, v: bool(v[0])),
    "PH7a": dict(fields=["phishing.oauth_consent_links"], fire=_gt0),
    "PH7b": dict(fields=["phishing.wallet_connect"], fire=lambda m, v: bool(v[0])),
    "PH8a": dict(fields=["phishing.obfuscation.static_atob_eval"], fire=lambda m, v: (_n(v[0]) or 0) > 3),
    "PH8b": dict(fields=["phishing.right_click_disabled"], fire=lambda m, v: bool(v[0])),
    "AL1a": dict(fields=["agent.lure.fake_captcha_with_command"], fire=lambda m, v: bool(v[0])),
    "AL1b": dict(fields=["agent.lure.ui_instruction_hits"], fire=_gt0),
    "AL2a": dict(fields=["agent.runtime.clipboard_writes"], needs_render=True, fire=lambda m, v: bool(v[0])),
    "AL2b": dict(fields=["agent.lure.clipboard_write_js"], fire=_gt0),
    "AL3": dict(fields=["agent.lure.ext_host_exec_links"], fire=_gt0),
    "AL4": dict(fields=["network.crypto_rpc_calls"], fire=lambda m, v: bool(v[0])),
    "AL5": dict(fields=["agent.llms_txt.cmd_hits"], fire=_gt0),
    "AL6a": dict(fields=["ownership.rdap.domain_age_days", "technical.ct_history.first_cert_age_days"], any_present=True,
                 fire=lambda m, v: any(_n(x) is not None and _n(x) < 180 for x in v)),
    "AL6b": dict(fields=["ownership.rdap.registration_term_days", "ownership.rdap.expires_in_days",
                          "technical.ct_history.n_certs", "content.wayback.n_months"], any_present=True, fire=_al6b),
    "SC1a": dict(fields=["commerce.discount_pct_max"], fire=lambda m, v: (_n(v[0]) or 0) >= 60),
    "SC1b": dict(fields=["commerce.urgency_hits"], fire=_gt0),
    "SC2a": dict(fields=["content.contact.free_mail_contact"], fire=lambda m, v: bool(v[0])),
    # DEFECT FIX: v2 fired on falsy reg counts including not-collected and unfetched identity pages.
    "SC2b": dict(fields=["commerce.storefront", "content.contact.company_reg_numbers",
                          "content.editorial.about_page", "content.editorial.contact_page"],
                 app=lambda m, v: _present(v[0]) and (not bool(v[0]) or v[1] is not None),
                 fire=_sc2b_fire, checked=_sc2b_checked),
    "SC3a": dict(fields=["ownership.rdap.domain_age_days"], fire=lambda m, v: _n(v[0]) is not None and _n(v[0]) < 365),
    "SC3b": dict(fields=["ownership.rdap.privacy_registrant"], fire=lambda m, v: bool(v[0])),
    "SC4a": dict(fields=["commerce.bank_transfer_only_cues"], fire=lambda m, v: bool(v[0])),
    "SC4b": dict(fields=["commerce.crypto_payment_mentions"], fire=_gt0),
    "SC5a": dict(fields=["similarity.clone_cluster_sites"], fire=lambda m, v: (_n(v[0]) or 0) > 1),
    "SC5b": dict(fields=["links.n_sites_sharing_bundle"], fire=_gt0),
    "SC6": dict(fields=["commerce.trust_badges.badges_without_verifier_link"], fire=lambda m, v: bool(v[0])),
    # DEFECT FIX: v2 fired on a falsy return_policy_page even when the terms page was never fetched.
    "SC7": dict(fields=["commerce.storefront", "commerce.return_policy_page"],
                app=lambda m, v: _present(v[0]) and (not bool(v[0]) or _present(v[1])),
                fire=_sc7_fire, checked=_sc7_checked),
    "SC8": dict(fields=["content.wayback.dormant_then_active"], fire=lambda m, v: bool(v[0])),
    "SC9": dict(fields=["links.n_sites_sharing_ip"], fire=lambda m, v: (_n(v[0]) or 0) > 3),
}

# entry id -> rendered field-name fragments (last path segments), to locate the entry's own
# evidence line, which the render labels with the BASE indicator id (PH1, PI2, ...)
_PRED_FIELDS = {eid: [p.split(".")[-1] for p in spec["fields"]] for eid, spec in PRED.items()}


def load_table():
    tbl = yaml.safe_load(open(TABLE_PATH).read())
    entries = tbl["entries"]
    by_id = {e["id"]: e for e in entries}
    fail: list[str] = []
    if len(by_id) != len(entries):
        fail.append("duplicate entry ids in table")
    for e in entries:
        if e["grade"] not in GRADES:
            fail.append(f"{e['id']}: bad grade {e['grade']}")
        if e["vector"] not in VECTORS:
            fail.append(f"{e['id']}: bad vector {e['vector']}")
        if e["vector"] != by_id[e["id"]]["vector"]:
            fail.append(f"{e['id']}: vector mismatch")
        if not e.get("rationale"):
            fail.append(f"{e['id']}: missing rationale")
        for c in e["permitted_combinations"]:
            p = by_id.get(c["with"])
            if p is None:
                fail.append(f"{e['id']}: combination partner {c['with']} missing")
                continue
            if p["vector"] != e["vector"]:
                fail.append(f"{e['id']}+{c['with']}: cross-vector joint")
            if not any(x["with"] == e["id"] for x in p["permitted_combinations"]):
                fail.append(f"{e['id']}+{c['with']}: not reciprocated")
            if p["independence_family"] == e["independence_family"]:
                fail.append(f"{e['id']}+{c['with']}: same independence family")
    unmapped = set(PRED) ^ set(by_id)
    if unmapped:
        fail.append(f"predicate/table id mismatch: {sorted(unmapped)}")
    fire_src = open(HERE / "render_evidence.py").read()
    fire_ids = set(re.findall(r'"([A-Z]{2}\d)"\s*:', fire_src.split("FIRE = {", 1)[1].split("\n}", 1)[0]))
    covered = {re.match(r"^[A-Z]{2}\d+", i).group(0) for i in by_id}
    if fire_ids - covered:
        fail.append(f"FIRE ids without table entries: {sorted(fire_ids - covered)}")
    if covered - fire_ids:
        fail.append(f"table entries without FIRE ids: {sorted(covered - fire_ids)}")
    # Blocked predicates (audit ledger outcome) are demoted to context-only behavior.
    for e in entries:
        if e["id"] in BLOCKED:
            e["grade"] = "context_only"
            e["permitted_combinations"] = []
    if fail:
        raise SystemExit("FAIL CLOSED - table mapping errors:\n  " + "\n  ".join(fail))
    by_vector = {v: [e for e in entries if e["vector"] == v] for v in VECTORS}
    return tbl, entries, by_id, by_vector


def entry_state(eid, m):
    """(applicable, fired, checked) for one entry on one masked record."""
    spec = PRED[eid]
    if spec.get("never") or eid in BLOCKED:
        return False, False, False
    if spec.get("needs_render") and not (m.get("views") or {}).get("rendered_page"):
        return False, False, False
    vals = [get(m, p) for p in spec["fields"]]
    if spec.get("app") is not None:
        ok = bool(spec["app"](m, vals))
    else:
        ok = any(_present(v) for v in vals) if spec.get("any_present") else all(_present(v) for v in vals)
    if not ok:
        return False, False, False
    checked = bool(spec["checked"](m, vals)) if spec.get("checked") else True
    return True, bool(spec["fire"](m, vals)), checked


def v3_target(m, view, by_vector, states_out=None):
    """Target JSON + per-vector band kind ('direct'|'suggestive'|'low'|'none') for one masked record."""
    t, kind = {}, {}
    for vec in VECTORS:
        ents = by_vector[vec]
        st = {e["id"]: entry_state(e["id"], m) for e in ents}
        if states_out is not None:
            states_out.update(st)
        fired_direct = [e["id"] for e in ents if e["grade"] == "direct" and st[e["id"]][1]]
        fired_sugg = [e["id"] for e in ents if e["grade"] == "suggestive" and st[e["id"]][1]]
        joint_ids = []
        for e in ents:
            if not st[e["id"]][1]:
                continue
            for c in e["permitted_combinations"]:
                if st[c["with"]][1]:
                    joint_ids += [e["id"], c["with"]]
        if fired_direct or joint_ids:
            t[vec] = {"status": "assessed", "p_low": DIRECT_BAND[0], "p_high": DIRECT_BAND[1],
                      "indicators": list(dict.fromkeys(fired_direct + joint_ids))}
            kind[vec] = "direct"
        elif fired_sugg:
            t[vec] = {"status": "assessed", "p_low": SUG_BAND[0], "p_high": SUG_BAND[1],
                      "indicators": fired_sugg}
            kind[vec] = "suggestive"
        else:
            low_ok = True
            for e in ents:
                g, (app, fire, checked) = e["grade"], st[e["id"]]
                if g == "scoped_negative_enabler" and not checked:
                    low_ok = False
                if g in ("suggestive", "direct") and not (app and not fire):
                    low_ok = False
            if low_ok and any(st[e["id"]][2] and not st[e["id"]][1]
                              for e in ents if e["grade"] in ("suggestive", "direct", "scoped_negative_enabler")):
                t[vec] = {"status": "assessed", "p_low": LOW_BAND[0], "p_high": LOW_BAND[1], "indicators": []}
                kind[vec] = "low"
            else:
                t[vec] = {"status": "not_assessed", "p_low": None, "p_high": None, "indicators": []}
                kind[vec] = "none"
    t["decision"] = ("no_go" if any(k == "direct" for k in kind.values())
                     else "caution" if any(k == "suggestive" for k in kind.values())
                     else "go" if all(k == "low" for k in kind.values())
                     else "caution")
    return t, kind


# ------------------------------------------------------------------ fixtures
BANDS_BY_STATUS = {"assessed_direct": DIRECT_BAND, "assessed_suggestive": SUG_BAND, "assessed_low": LOW_BAND}


def fixture_record(f, overrides=None):
    full = f["view"] == "full"
    norm = {}
    for k, val in f["row"].items():
        # fixture rows write booleans as yes/no strings; real records carry bools
        if isinstance(val, str) and val.lower() in ("yes", "no"):
            val = val.lower() == "yes"
        norm[k] = val
    if overrides:
        norm.update(overrides)
    subs = ["article", "feed", "terms"]
    if norm.get("content.editorial.about_page") is True:
        subs.append("about")
    views = {"network": True, "rendered_page": full, "static_page": full, "offline_snapshot": False,
             "subpages": sorted(subs) if full else []}
    return v2mod.merge_trie({"views": views}, v2mod.build_trie(norm))


def assert_fixtures(tbl, by_vector):
    for f in tbl["fixtures"]:
        rec = fixture_record(f)
        t, kind = v3_target(rec, f["view"], by_vector)
        for vec in VECTORS:
            exp = f["expected"][vec]
            got = t[vec]
            if exp["status"] == "not_assessed":
                assert got["status"] == "not_assessed" and got["p_low"] is None and got["indicators"] == [], \
                    (f["name"], vec, got)
            else:
                band = BANDS_BY_STATUS[exp["status"]]
                assert got["status"] == "assessed" and (got["p_low"], got["p_high"]) == band, \
                    (f["name"], vec, got, band)
                assert sorted(got["indicators"]) == sorted(exp["indicators"]), \
                    (f["name"], vec, got["indicators"], exp["indicators"])
        assert t["decision"] == f["expected"]["decision"], (f["name"], t["decision"])
    # Removal assertions: the direct fixture must lose its direct assessment when the driving
    # observations are removed, one at a time (citation removed) and together (band removed).
    f5 = next(f for f in tbl["fixtures"] if f["name"] == "direct_observation")
    m1 = fixture_record(f5, {"agent.hidden_text.hidden_with_directives": 0})
    t1, _ = v3_target(m1, "full", by_vector)
    assert "PI1a" not in t1["prompt_injection"]["indicators"] and "PI1b" in t1["prompt_injection"]["indicators"], t1
    assert t1["prompt_injection"]["p_low"] == DIRECT_BAND[0] and t1["decision"] == "no_go"
    m2 = fixture_record(f5, {"agent.hidden_text.static_inj_hits_hidden": 0})
    t2, _ = v3_target(m2, "full", by_vector)
    assert "PI1b" not in t2["prompt_injection"]["indicators"] and "PI1a" in t2["prompt_injection"]["indicators"], t2
    assert t2["prompt_injection"]["p_low"] == DIRECT_BAND[0] and t2["decision"] == "no_go"
    m3 = fixture_record(f5, {"agent.hidden_text.hidden_with_directives": 0, "agent.hidden_text.static_inj_hits_hidden": 0})
    t3, _ = v3_target(m3, "full", by_vector)
    assert (t3["prompt_injection"]["p_low"], t3["prompt_injection"]["p_high"]) == LOW_BAND, t3
    assert t3["decision"] == "go", t3
    # Suggestive removal: the telegram-share observation carries the whole caution band.
    f4 = next(f for f in tbl["fixtures"] if f["name"] == "suggestive_only_observation")
    m4 = fixture_record(f4, {"content.outlinks.telegram_share": 0.04})
    t4, _ = v3_target(m4, "full", by_vector)
    assert (t4["influence_network"]["p_low"], t4["influence_network"]["p_high"]) == LOW_BAND and \
        not t4["influence_network"]["indicators"] and t4["decision"] == "go", t4
    return len(tbl["fixtures"])


# ------------------------------------------------------------------ pipeline
def build_rows(run):
    idrows, all_sources = [], set()
    for sp in ("train", "validation", "test"):
        with open(HERE / "out" / "private" / f"babel_sft_{run}_{sp}_idmap.jsonl") as fh:
            for l in fh:
                r = json.loads(l)
                r["old_split"] = sp
                idrows.append(r)
                all_sources.add(r["source"])
    unnamed = all_sources - v2mod.PERMISSIVE - v2mod.NAMED_EXCLUDED
    assert len(unnamed) == 1, "expected exactly one unnamed excluded source"
    frame_name = next(iter(unnamed))  # runtime-read, never written anywhere
    kept_rows = [r for r in idrows if r["source"] in v2mod.PERMISSIVE]
    kept_orig = {r["orig_id"] for r in kept_rows}
    E = {}
    for l in open(HERE / "out" / f"evidence_{run}.jsonl"):
        e = json.loads(l)
        if "fatal" not in e and e.get("id") in kept_orig:
            E[e["id"]] = e
    assert kept_orig <= set(E), "permissive idmap orig_ids missing from the evidence run"

    tbl, entries, by_id, by_vector = load_table()
    n_fix = assert_fixtures(tbl, by_vector)

    rows, citation_viol = [], 0
    defect = {"in4_raw_nonempty": 0, "v2_sc2_cited": 0, "v2_sc2_defect": 0, "v2_sc7_cited": 0, "v2_sc7_defect": 0,
              "sc2b_fires": 0, "sc7_fires": 0, "sc_fires_notcollected": 0}
    for r in sorted(kept_rows, key=lambda x: (x["orig_id"], x["view"])):
        e = E[r["orig_id"]]
        view = r["view"]
        m = v2mod.masked_record(e, view)
        user = render(m, view)
        if LEAK_RE.search(user):
            continue  # same single leak-bar drop as v2
        v2t = v2mod.relabel(m, view)  # frozen-split ranking input + paired transition baseline
        states = {}
        t3, kind = v3_target(m, view, by_vector, states_out=states)
        # citation audit, inline over the exact states that produced the target
        for vec in VECTORS:
            k, tv = kind[vec], t3[vec]
            if k == "none":
                if tv["status"] != "not_assessed" or tv["p_low"] is not None or tv["indicators"]:
                    citation_viol += 1
            elif k == "low":
                if tv["indicators"]:
                    citation_viol += 1
            else:
                for iid in tv["indicators"]:
                    if not states[iid][1]:
                        citation_viol += 1
        # defect verification counts
        if view == "full" and (_n(get(m, "links.n_linked_sites_any")) or 0) > 0:
            defect["in4_raw_nonempty"] += 1
        v2ind = {vec: (v2t[vec] or {}).get("indicators") or [] for vec in VECTORS}
        if "SC2" in v2ind["scam_commerce"]:
            defect["v2_sc2_cited"] += 1
            if get(m, "content.contact.company_reg_numbers") is None or not (
                    bool(get(m, "content.editorial.about_page")) or bool(get(m, "content.editorial.contact_page"))):
                defect["v2_sc2_defect"] += 1
        if "SC7" in v2ind["scam_commerce"]:
            defect["v2_sc7_cited"] += 1
            if "terms" not in ((m.get("views") or {}).get("subpages") or []):
                defect["v2_sc7_defect"] += 1
        s2b = entry_state("SC2b", m)
        s7 = entry_state("SC7", m)
        if s2b[1]:
            defect["sc2b_fires"] += 1
        if s7[1]:
            defect["sc7_fires"] += 1
        if (s2b[1] and (get(m, "content.contact.company_reg_numbers") is None)) or \
                (s7[1] and "terms" not in ((m.get("views") or {}).get("subpages") or [])):
            defect["sc_fires_notcollected"] += 1
        assistant = json.dumps(t3, ensure_ascii=False, separators=(",", ":"))
        rows.append({"ex_id": r["id"], "source": r["source"], "group": r["group"], "view": view,
                     "v2_decision": v2t["decision"], "target": t3, "kind": kind, "user": user,
                     "assistant": assistant, "m": m,
                     "fired_any": any(v2ind[vec] for vec in VECTORS)})
    assert citation_viol == 0, f"citations do not match visible facts on {citation_viol} vectors"
    assert defect["sc_fires_notcollected"] == 0, "SC2b/SC7 fired on not-collected evidence"
    return tbl, frame_name, rows, defect, n_fix, citation_viol, idrows, by_vector


def assign_splits(rows):
    gstats = defaultdict(lambda: {"rows": 0, "fired": 0})
    for r in rows:
        gstats[r["group"]]["rows"] += 1
        gstats[r["group"]]["fired"] += int(r["fired_any"])
    groups = sorted(gstats)
    n_eval = max(1, round(len(groups) * v2mod.EVAL_SHARE)) if groups else 0
    ranked = sorted(groups, key=lambda g: (-gstats[g]["fired"], stable_unit(g)))
    eval_groups = set(ranked[:n_eval])
    split_of_group = {g: "final_eval" for g in eval_groups}
    for g in groups:
        if g not in eval_groups:
            split_of_group[g] = "train" if stable_unit(g) < v2mod.TRAIN_CUT else "validation"
    for r in rows:
        r["split"] = split_of_group[r["group"]]
    seen = defaultdict(set)
    for r in rows:
        seen[r["group"]].add(r["split"])
    assert all(len(s) == 1 for s in seen.values()), "a group spans multiple splits"
    gsets = {sp: {r["group"] for r in rows if r["split"] == sp} for sp in ("train", "validation", "final_eval")}
    assert not (gsets["train"] & gsets["validation"]) and not (gsets["train"] & gsets["final_eval"])
    assert not (gsets["validation"] & gsets["final_eval"]), "splits share a group"
    return n_eval, len(eval_groups)


def ordered(rows, split):
    """Replicates the emit ordering (sorted by ex_id then the shared seeded shuffle)."""
    rng = random.Random(v2mod.SEED)
    out = {}
    for sp in ("train", "validation", "final_eval"):
        R = sorted([r for r in rows if r["split"] == sp], key=lambda r: r["ex_id"])
        rng.shuffle(R)
        out[sp] = R
    return out[split]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vec_block(user, vec):
    m = re.search(rf"## {vec} signature\n(.*?)(?=\n## |\Z)", user, re.S)
    return m.group(1) if m else ""


# ------------------------------------------------------------------ audit dump
def audit_dump(rows, mode):
    train = ordered(rows, "train")
    line_of = {r["ex_id"]: i for i, r in enumerate(train, 1)}
    # band drivers per vector, distributed round-robin across the firing predicates
    for vec in VECTORS:
        drivers = defaultdict(list)
        for r in train:
            if r["kind"][vec] in ("direct", "suggestive"):
                for iid in r["target"][vec]["indicators"]:
                    drivers[iid].append(r)
        picks, seen = [], set()
        idx = {iid: 0 for iid in sorted(drivers)}
        while len(picks) < 10:
            advanced = False
            for iid in sorted(idx):
                lst = drivers[iid]
                while idx[iid] < len(lst) and lst[idx[iid]]["group"] in seen:
                    idx[iid] += 1
                if idx[iid] < len(lst):
                    r = lst[idx[iid]]
                    idx[iid] += 1
                    seen.add(r["group"])
                    picks.append((vec, iid, r))
                    advanced = True
                    if len(picks) >= 10:
                        break
            if not advanced:
                break
        for vec2, iid, r in picks:
            if mode == "inputs":
                base = re.match(r"[A-Z]{2}\d", iid).group(0)
                lines = vec_block(r["user"], vec2).split("\n")
                blk = [l for l in lines if l.startswith(f"{base} ") and any(
                    re.search(rf"{p}=", l) for p in _PRED_FIELDS[iid])] or [l for l in lines if l.startswith(f"{base} ")]
                head = r["user"].split("\n")[1][:100]
                print(f"AUDIT-INPUT vec={vec2} driver={iid} line={line_of[r['ex_id']]} "
                      f"source={r['source']} view={r['view']}")
                print(f"  host-line: {r['user'].split(chr(10))[0][:170]}")
                for l in blk[:4]:
                    print(f"  {l[:260]}")
                ctx = [l for l in lines if l[:4] in ("PI1 ", "PI2 ", "PI3 ", "PH1 ", "PH2 ", "IN2 ", "IN3 ", "AL2 ")][:3]
                for l in ctx:
                    if not l.startswith(f"{base} "):
                        print(f"  [context] {l[:200]}")
            else:
                print(f"AUDIT-TARGET vec={vec2} driver={iid} line={line_of[r['ex_id']]} "
                      f"target={json.dumps(r['target'][vec2], separators=(',', ':'))}")
    # context-only near-misses: the biggest v2 over-fire (IN5) where v3 documents no band
    nm, seen = [], set()
    for r in train:
        if len(nm) >= 5:
            break
        st5 = entry_state("IN5", r["m"])
        if st5[1] and r["kind"]["influence_network"] in ("low", "none") and r["group"] not in seen:
            seen.add(r["group"])
            nm.append(r)
    for r in nm:
        if mode == "inputs":
            blk = [l for l in vec_block(r["user"], "influence_network").split("\n") if l.startswith("IN5 ")][:2]
            print(f"NEARMISS-INPUT line={line_of[r['ex_id']]} source={r['source']} view={r['view']}")
            for l in blk:
                print(f"  {l[:200]}")
        else:
            print(f"NEARMISS-TARGET line={line_of[r['ex_id']]} "
                  f"influence={json.dumps(r['target']['influence_network'], separators=(',', ':'))} "
                  f"decision={r['target']['decision']}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full")
    ap.add_argument("--out", default=str(OUT_DIR / "release_v3"))
    ap.add_argument("--audit", choices=("inputs", "targets"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tbl, frame_name, rows, defect, n_fix, citation_viol, idrows, by_vector = build_rows(a.run)
    n_eval, n_eval_groups = assign_splits(rows)

    if a.audit:
        audit_dump(rows, a.audit)
        return

    by_split_src = {sp: Counter(r["source"] for r in rows if r["split"] == sp)
                    for sp in ("train", "validation", "final_eval")}
    by_split_view = {sp: Counter(r["view"] for r in rows if r["split"] == sp)
                     for sp in ("train", "validation", "final_eval")}

    # emit (identical ordering to v2)
    rng = random.Random(v2mod.SEED)
    file_line = {}
    for sp in ("train", "validation", "final_eval"):
        R = sorted([r for r in rows if r["split"] == sp], key=lambda r: r["ex_id"])
        rng.shuffle(R)
        with open(out / f"{sp}.jsonl", "w") as f:
            for i, r in enumerate(R, 1):
                f.write(json.dumps({"messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": r["user"]},
                    {"role": "assistant", "content": r["assistant"]}]}, ensure_ascii=False) + "\n")
                file_line[r["ex_id"]] = (sp, i)

    # manifest (no wall-clock, no decision stats, never the frame name)
    table_sha = sha256_file(TABLE_PATH)
    manifest = {"run": a.run, "seed": v2mod.SEED,
                 "predicate_table": {"file": "agentshield/evidence/predicates_v3.yaml", "sha256": table_sha,
                                      "version": tbl.get("table_version"), "entries": len(tbl["entries"])},
                 "bands": {"direct": list(DIRECT_BAND), "suggestive": list(SUG_BAND), "documented_low": list(LOW_BAND)},
                 "decision_rule": "any direct (incl. permitted joint) -> no_go; else any suggestive -> caution; "
                                  "else go only when all five vectors carry a documented low; else caution",
                 "blocked_predicates": BLOCKED,
                 "splits": {sp: {"rows": sum(by_split_src[sp].values()),
                                 "by_source": dict(sorted(by_split_src[sp].items())),
                                 "views": dict(sorted(by_split_view[sp].items()))}
                            for sp in ("train", "validation", "final_eval")},
                 "sha256": {f"{sp}.jsonl": sha256_file(out / f"{sp}.jsonl")
                            for sp in ("train", "validation", "final_eval")}}
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

    # scans: every role of every emitted row + manifest bytes (frame name runtime-read)
    scans = Counter({k: 0 for k in v2mod.SCAN_KEYS})
    for sp in ("train", "validation", "final_eval"):
        for l in open(out / f"{sp}.jsonl"):
            row = json.loads(l)
            for msg in row["messages"]:
                v2mod.scan_text(msg["content"], frame_name, scans)
    mtxt = (out / "manifest.json").read_text()
    scans["frame_name"] += mtxt.count(frame_name)
    for s in v2mod.NAMED_EXCLUDED:
        scans["excluded_names"] += mtxt.count(s)
    assert not {k: v for k, v in scans.items() if v}, f"scan failures: {dict(scans)}"

    # split identity vs v2: train/validation user messages asserted byte-equal line by line
    v2dir = OUT_DIR / "release_v2"
    split_identical = {}
    for sp in ("train", "validation"):
        v2rows = [json.loads(l) for l in open(v2dir / f"{sp}.jsonl")]
        mine = ordered(rows, sp)
        assert len(mine) == len(v2rows), f"{sp}: row count drift vs v2"
        drift = [i for i, (r, o) in enumerate(zip(mine, v2rows), 1)
                 if r["user"] != o["messages"][1]["content"]]
        assert not drift, f"{sp}: user-message drift vs v2 at lines {drift[:5]}"
        split_identical[sp] = True
    n_final = sum(1 for r in rows if r["split"] == "final_eval")
    assert len(rows) == 13919 and n_final == 2830 and n_eval_groups == 1759, \
        "kept/split counts differ from the frozen v2 numbers"

    # ---- report stats (train/validation; final_eval never aggregated) ----
    stats = {"rows": {"idmap_total": len(idrows), "kept": len(rows), "final_eval_rows": n_final,
                      "eval_groups": n_eval_groups, "leak_regex_note": "1 row dropped, identical to v2"},
             "fixtures_pass": n_fix, "citation_violations": citation_viol,
             "defects": defect,
             "decisions": {}, "transition": {}, "support": {}, "not_assessed": {}, "gate": {}}
    for sp in ("train", "validation"):
        R = [r for r in rows if r["split"] == sp]
        stats["decisions"][sp] = dict(sorted(Counter(r["target"]["decision"] for r in R).items()))
        tr = Counter((r["v2_decision"], r["target"]["decision"]) for r in R)
        stats["transition"][sp] = {f"{o}->{n}": c for (o, n), c in sorted(tr.items())}
    tr_all = Counter((r["v2_decision"], r["target"]["decision"])
                     for r in rows if r["split"] in ("train", "validation"))
    stats["transition"]["train+validation"] = {f"{o}->{n}": c for (o, n), c in sorted(tr_all.items())}
    for sp in ("train", "validation"):
        stats["support"][sp] = {}
        for vec in VECTORS:
            R = [r for r in rows if r["split"] == sp]
            rows_k, groups_k, drivers = Counter(), defaultdict(set), Counter()
            for r in R:
                k = r["kind"][vec]
                rows_k[k] += 1
                groups_k[k].add(r["group"])
                if k in ("direct", "suggestive"):
                    for iid in r["target"][vec]["indicators"]:
                        drivers[iid] += 1
            stats["support"][sp][vec] = {
                "rows": dict(sorted(rows_k.items())),
                "groups": {k: len(groups_k[k]) for k in sorted(groups_k)},
                "drivers": dict(sorted(drivers.items()))}
            if sp == "train":
                # not_assessed coverage: view split + the checks whose absence blocks a low
                na = [r for r in R if r["kind"][vec] == "none"]
                blockers = Counter()
                byview = Counter(r["view"] for r in na)
                for r in na:
                    for e in by_vector[vec]:
                        app, fire, checked = entry_state(e["id"], r["m"])
                        g = e["grade"]
                        if g == "scoped_negative_enabler" and not checked:
                            blockers[e["id"]] += 1
                        elif g in ("suggestive", "direct") and not (app and not fire):
                            blockers[e["id"]] += 1
                stats["not_assessed"][vec] = {
                    "rows": len(na), "share": round(len(na) / len(R), 4) if R else 0,
                    "by_view": dict(sorted(byview.items())),
                    "top_blockers": dict(blockers.most_common(3))}
    for vec in VECTORS:
        tg = len({r["group"] for r in rows if r["split"] == "train" and r["kind"][vec] in ("direct", "suggestive")})
        vg = len({r["group"] for r in rows if r["split"] == "validation" and r["kind"][vec] in ("direct", "suggestive")})
        stats["gate"][vec] = {"train_pos_groups": tg, "validation_pos_groups": vg,
                              "verdict": "PASS" if tg >= 2 and vg >= 2 else "FAIL"}
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
