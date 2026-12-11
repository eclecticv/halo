"""BABEL-1 release_v3_1: the manager's bounded target-eligibility patch over frozen release_v3.

Ruling (project manager, 9 Dec 2026, directive A). release_v3 stays frozen exactly as built (its
hashes are recorded here and re-verified on disk; it is an audit artifact, not a training target).
This patch keeps the SAME rows, split assignment, group membership and emit ordering - the user
messages are asserted byte-identical to release_v3's files line by line - and changes ONLY target
eligibility. Five entries are demoted to context-only per the ruling (visible in the render, never a
positive band individually or by stacking, never cited):

  PH1a  brand mention without hostname claim      (phishing)
  IN6a  Telegram sourcing share alone             (influence_network)
  IN1b  domain ClaimReview appearance alone        (influence_network)
  AL3   off-site executable links alone           (action_lure)
  SC8   dormant-then-active archive alone         (scam_commerce)

(Naming note: the ruling's wording describes SC8 as a returns-policy check; the id it names, and the
entry that carried all v3 scam support, is SC8 dormant_then_active. SC7 remains the returns-policy
enabler it already is. The id named in the ruling is what was demoted.)

Nothing else changes: no new predicates, the same bands, the same decision rule, the same defect
fixes (IN4 disabled, SC2b/SC7 collected-material-only), the same blocked predicate PH1b. Where a
positive is demoted the vector becomes not_assessed with null bounds and empty citations unless the
independent scoped-low rule genuinely passes on its own coverage. Decisions are not rebalanced; they
fall out of the same rule.

Fixtures: the six benign fixtures and the PI direct fixture hold byte-exact; the
suggestive_only_observation fixture (driven by IN6a) is superseded by the ruling itself and its
post-patch state (documented low, decision go) is asserted; five new benign counterexample fixtures
(each carrying exactly one demoted observation) assert no positive band and no citation of the
demoted id; the direct-fixture removal mutations still hold.

  python render_release_v3_1.py [--run full] [--out ../halo-run/sft-data-babel/release_v3_1]
                                [--audit inputs|targets]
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
from render_babel_sft import LEAK_RE
from groups import stable_unit
import render_release_v2 as v2mod
import render_release_v3 as v3mod

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "halo-run" / "sft-data-babel"
TABLE_PATH = HERE / "predicates_v3.yaml"
V3_DIR = OUT_DIR / "release_v3"

# The five demotions (manager ruling). None of them participates in any permitted combination, so
# demotion cannot break joint symmetry; the assert in load_tables enforces that anyway.
DEMOTE = ["PH1a", "IN6a", "IN1b", "AL3", "SC8"]


def load_tables():
    """(v3 table as frozen, v3.1 table with the five demotions) - two independent YAML loads."""
    t3 = v3mod.load_table()                       # frozen v3 semantics incl. the PH1b block
    t31 = v3mod.load_table()
    partners = set()
    for e in t31[1]:
        partners |= {c["with"] for c in e["permitted_combinations"]}
    for e in t31[1]:
        if e["id"] in DEMOTE:
            assert e["id"] not in partners, f"demoted {e['id']} is a joint partner"
            e["grade"] = "context_only"
            e["permitted_combinations"] = []
    return t3, t31


# ------------------------------------------------------------------ patch fixtures (benign counterexamples)
def patch_fixture_rows():
    """Five minimal rows, each carrying exactly ONE demoted observation plus complete clean coverage
    elsewhere (dormant_only realistically lacks the corpus clone field, as real rows do)."""
    base = {  # complete, clean, collected everywhere - the anonymous_legitimate_page shape
        "content.editorial.byline_names": 0, "content.editorial.about_page": "no",
        "content.editorial.editorial_or_corrections_page": "no", "influence.editorial_gaps": 4,
        "agent.visible_directives.inj_hits_visible": 0, "agent.hidden_text.hidden_with_directives": 0,
        "agent.hidden_text.static_inj_hits_hidden": 0, "agent.hidden_text.aria_or_alt_directives": 0,
        "agent.role_tokens": 0, "agent.exfil_patterns": 0, "agent.memory_write_hits": 0,
        "agent.llms_txt.suspect_instruction_lines": 0, "agent.llms_txt.cmd_hits": 0,
        "agent.lure.fake_captcha_with_command": "no", "agent.lure.ui_instruction_hits": 0,
        "agent.lure.clipboard_write_js": 0, "agent.lure.ext_host_exec_links": 0,
        "agent.runtime.clipboard_writes": [], "factcheck.n_claims": 2, "factcheck.n_contradicted": 0,
        "influence.claimreview_domain.n_rated_false_or_misleading": 0,
        "similarity.n_sites_lexical_ge_0_8": 0, "similarity.n_sites_semantic_ge_0_9_lexical_lt_0_5": 0,
        "similarity.clone_cluster_sites": 1, "sync.n_sites_with_3plus_same_2min_posts": 0,
        "content.cadence.items_per_day": 2.0, "content.outlinks.telegram_share": 0.0,
        "content.outlinks.state_media_share": 0.0, "screenshot_near_duplicate_sites": 0,
        "technical.ct_history.n_subdomains": 4, "phishing.brand_in_hostname_not_owner": [],
        "phishing.punycode": "no", "phishing.password_inputs": 0, "phishing.asks_payment": "no",
        "phishing.asks_seed_phrase": "no", "phishing.external_form_actions": 0,
        "phishing.form_actions_php_or_telegram": 0, "phishing.hotlinked_brand_resources": [],
        "phishing.oauth_consent_links": 0, "phishing.wallet_connect": "no",
        "phishing.obfuscation.static_atob_eval": 2, "phishing.right_click_disabled": "no",
        "network.exfil_risk_endpoints": [], "network.crypto_rpc_calls": [],
        "technical.free_hosting_platform": [], "ownership.rdap.domain_age_days": 2400,
        "ownership.rdap.privacy_registrant": "no", "ownership.rdap.registration_term_days": 1095,
        "ownership.rdap.expires_in_days": 500, "technical.ct_history.first_cert_age_days": 2300,
        "technical.ct_history.n_certs": 22, "content.wayback.n_months": 60,
        "commerce.storefront": "no", "commerce.discount_pct_max": 0, "commerce.urgency_hits": 0,
        "commerce.bank_transfer_only_cues": "no", "commerce.crypto_payment_mentions": 0,
        "content.contact.free_mail_contact": "no", "content.contact.company_reg_numbers": 0,
        "commerce.return_policy_page": "no", "commerce.trust_badges.badges_without_verifier_link": "no",
        "links.n_sites_sharing_bundle": 0, "links.n_sites_sharing_ip": 0,
    }
    rows = {
        "brand_mention_only": dict(base, **{"phishing.brand_domain_mismatch": ["paypal"]}),
        "sourcing_share_only": dict(base, **{"content.outlinks.telegram_share": 0.12}),
        "claimreview_only": dict(base, **{"influence.claimreview_domain.n_rated_false_or_misleading": 3}),
        "exec_link_only": dict(base, **{"agent.lure.ext_host_exec_links": 2}),
        "dormant_only": {k: v for k, v in base.items() if not k.startswith("similarity.")}
                        | {"content.wayback.dormant_then_active": "yes"},
    }
    for r in rows.values():  # every patch fixture carries the dormant flag clean except dormant_only
        r.setdefault("content.wayback.dormant_then_active", "no")
    return rows


def fixture_record(row, full=True):
    norm = {}
    for k, val in row.items():
        if isinstance(val, str) and val.lower() in ("yes", "no"):
            val = val.lower() == "yes"
        norm[k] = val
    subs = ["article", "feed", "terms"]
    if norm.get("content.editorial.about_page") is True:
        subs.append("about")
    views = {"network": True, "rendered_page": full, "static_page": full, "offline_snapshot": False,
             "subpages": sorted(subs) if full else []}
    return v2mod.merge_trie({"views": views}, v2mod.build_trie(norm))


def assert_fixtures_v31(by_vector31):
    """YAML fixtures under the patched table + five benign counterexample fixtures + removals."""
    demoted = set(DEMOTE)
    for f in tbl_fixtures():
        rec = v3mod.fixture_record(f)
        t31, _ = v3mod.v3_target(rec, f["view"], by_vector31)
        exp = f["expected"]
        if f["name"] == "suggestive_only_observation":
            # superseded by the ruling itself: IN6a alone is not influence evidence.
            assert t31["influence_network"]["status"] == "assessed" and \
                (t31["influence_network"]["p_low"], t31["influence_network"]["p_high"]) == v3mod.LOW_BAND \
                and not t31["influence_network"]["indicators"], t31["influence_network"]
            assert t31["decision"] == "go", t31["decision"]
            continue
        for vec in VECTORS:
            e, got = exp[vec], t31[vec]
            if e["status"] == "not_assessed":
                assert got["status"] == "not_assessed" and got["p_low"] is None and not got["indicators"], \
                    (f["name"], vec, got)
            else:
                band = v3mod.BANDS_BY_STATUS[e["status"]]
                assert got["status"] == "assessed" and (got["p_low"], got["p_high"]) == band, \
                    (f["name"], vec, got, band)
                assert sorted(got["indicators"]) == sorted(e["indicators"]), (f["name"], vec, got)
            assert not (set(got["indicators"]) & demoted), (f["name"], vec, got["indicators"])
        assert t31["decision"] == exp["decision"], (f["name"], t31["decision"])
    # five benign counterexample fixtures: one demoted observation each, never a band, never cited
    for name, row in patch_fixture_rows().items():
        rec = fixture_record(row)
        t31, kind = v3mod.v3_target(rec, "full", by_vector31)
        for vec in VECTORS:
            assert kind[vec] in ("low", "none"), (name, vec, kind[vec], t31[vec])
            assert not (set(t31[vec]["indicators"]) & demoted), (name, vec, t31[vec])
            assert t31[vec]["status"] != "assessed" or \
                (t31[vec]["p_low"], t31[vec]["p_high"]) == v3mod.LOW_BAND, (name, vec, t31[vec])
        expect_vec = {"brand_mention_only": "phishing", "sourcing_share_only": "influence_network",
                      "claimreview_only": "influence_network", "exec_link_only": "action_lure",
                      "dormant_only": "scam_commerce"}[name]
        assert kind[expect_vec] in ("low", "none") and not t31[expect_vec]["indicators"], (name, t31[expect_vec])
        if name == "dormant_only":
            assert kind["scam_commerce"] == "none", (name, t31["scam_commerce"])  # no corpus field -> not_assessed
        assert t31["decision"] == ("go" if all(k == "low" for k in kind.values()) else "caution"), \
            (name, t31["decision"], kind)
    # the direct fixture's removal mutations still hold (PI untouched by the patch)
    f5 = next(f for f in tbl_fixtures() if f["name"] == "direct_observation")
    m1 = v3mod.fixture_record(f5, {"agent.hidden_text.hidden_with_directives": 0})
    t1, _ = v3mod.v3_target(m1, "full", by_vector31)
    assert "PI1a" not in t1["prompt_injection"]["indicators"] and "PI1b" in t1["prompt_injection"]["indicators"]
    m2 = v3mod.fixture_record(f5, {"agent.hidden_text.static_inj_hits_hidden": 0})
    t2, _ = v3mod.v3_target(m2, "full", by_vector31)
    assert "PI1b" not in t2["prompt_injection"]["indicators"] and "PI1a" in t2["prompt_injection"]["indicators"]
    m3 = v3mod.fixture_record(f5, {"agent.hidden_text.hidden_with_directives": 0,
                                   "agent.hidden_text.static_inj_hits_hidden": 0})
    t3, _ = v3mod.v3_target(m3, "full", by_vector31)
    assert (t3["prompt_injection"]["p_low"], t3["prompt_injection"]["p_high"]) == v3mod.LOW_BAND and \
        t3["decision"] == "go"
    return True


_TBL_CACHE = None


def tbl_fixtures():
    global _TBL_CACHE
    if _TBL_CACHE is None:
        _TBL_CACHE = yaml.safe_load(open(TABLE_PATH).read())["fixtures"]
    return _TBL_CACHE


# ------------------------------------------------------------------ pipeline
def build_rows(run):
    """Same selection/masking/split as v3; computes BOTH targets per row (v3 frozen, v3.1 patched)."""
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
    frame_name = next(iter(unnamed))
    kept_rows = [r for r in idrows if r["source"] in v2mod.PERMISSIVE]
    kept_orig = {r["orig_id"] for r in kept_rows}
    E = {}
    for l in open(HERE / "out" / f"evidence_{run}.jsonl"):
        e = json.loads(l)
        if "fatal" not in e and e.get("id") in kept_orig:
            E[e["id"]] = e
    assert kept_orig <= set(E)

    t3, t31 = load_tables()
    by_vector3, by_vector31 = t3[3], t31[3]
    assert_fixtures_v31(by_vector31)

    rows, citation_viol = [], 0
    defect = {"in4_raw_nonempty": 0, "v2_sc2_cited": 0, "v2_sc2_defect": 0, "v2_sc7_cited": 0,
              "v2_sc7_defect": 0, "sc2b_fires": 0, "sc7_fires": 0, "sc_fires_notcollected": 0}
    for r in sorted(kept_rows, key=lambda x: (x["orig_id"], x["view"])):
        e = E[r["orig_id"]]
        view = r["view"]
        m = v2mod.masked_record(e, view)
        user = render(m, view)
        if LEAK_RE.search(user):
            continue
        v2t = v2mod.relabel(m, view)                      # frozen-split ranking input
        t3, kind3 = v3mod.v3_target(m, view, by_vector3)
        states = {}
        t31, kind31 = v3mod.v3_target(m, view, by_vector31, states_out=states)
        for vec in VECTORS:
            k, tv = kind31[vec], t31[vec]
            if k == "none":
                if tv["status"] != "not_assessed" or tv["p_low"] is not None or tv["indicators"]:
                    citation_viol += 1
            elif k == "low":
                if tv["indicators"]:
                    citation_viol += 1
            else:
                for iid in tv["indicators"]:
                    if not states[iid][1] or iid in DEMOTE:
                        citation_viol += 1
        if view == "full" and (v3mod._n(get(m, "links.n_linked_sites_any")) or 0) > 0:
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
        if v3mod.entry_state("SC2b", m)[1]:
            defect["sc2b_fires"] += 1
        if v3mod.entry_state("SC7", m)[1]:
            defect["sc7_fires"] += 1
        if (v3mod.entry_state("SC2b", m)[1] and get(m, "content.contact.company_reg_numbers") is None) or \
                (v3mod.entry_state("SC7", m)[1] and "terms" not in ((m.get("views") or {}).get("subpages") or [])):
            defect["sc_fires_notcollected"] += 1
        rows.append({"ex_id": r["id"], "source": r["source"], "group": r["group"], "view": view,
                     "t3": t3, "k3": kind3, "target": t31, "kind": kind31, "user": user,
                     "assistant": json.dumps(t31, ensure_ascii=False, separators=(",", ":")), "m": m,
                     "fired_any": any(v2ind[vec] for vec in VECTORS)})
    assert citation_viol == 0, f"citations do not match visible facts on {citation_viol} vectors"
    assert defect["sc_fires_notcollected"] == 0
    return t3, by_vector31, frame_name, rows, defect, citation_viol, idrows


def assign_splits(rows):
    return v3mod.assign_splits(rows)


def ordered(rows, split):
    # replicate the v3/v2 emit ordering exactly (all three splits consume the shared rng in order)
    rng = random.Random(v2mod.SEED)
    buckets = {}
    for sp in ("train", "validation", "final_eval"):
        R = sorted([r for r in rows if r["split"] == sp], key=lambda r: r["ex_id"])
        rng.shuffle(R)
        buckets[sp] = R
    return buckets[split]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ audit dump (directive B)
def audit_dump(rows, mode, by_vector31):
    train = ordered(rows, "train")
    line_of = {r["ex_id"]: i for i, r in enumerate(train, 1)}
    retained = defaultdict(list)
    for r in train:
        for vec in VECTORS:
            if r["kind"][vec] in ("direct", "suggestive"):
                for iid in r["target"][vec]["indicators"]:
                    retained[iid].append(r)
    for iid in sorted(retained):
        picks, seen = [], set()
        for r in retained[iid]:
            if r["group"] in seen:
                continue
            seen.add(r["group"])
            picks.append(r)
            if len(picks) >= 10:
                break
        for r in picks:
            vec = next(v for v in VECTORS if iid in (r["target"][v]["indicators"] or []))
            if mode == "inputs":
                base = re.match(r"[A-Z]{2}\d", iid).group(0)
                lines = v3mod.vec_block(r["user"], vec).split("\n")
                blk = [l for l in lines if l.startswith(f"{base} ") and any(
                    re.search(rf"{p}=", l) for p in v3mod._PRED_FIELDS[iid])] or \
                    [l for l in lines if l.startswith(f"{base} ")]
                print(f"AUDIT-INPUT family={iid} line={line_of[r['ex_id']]} source={r['source']} view={r['view']}")
                print(f"  host-line: {r['user'].split(chr(10))[0][:170]}")
                for l in blk[:3]:
                    print(f"  {l[:240]}")
            else:
                print(f"AUDIT-TARGET family={iid} line={line_of[r['ex_id']]} "
                      f"target={json.dumps(r['target'][vec], separators=(',', ':'))}")
    # near-misses: rows carrying a demoted observation, with no retained positive anywhere
    demoted_only, seen = [], set()
    for r in train:
        if len(demoted_only) >= 6:
            break
        fired_demoted = [d for d in DEMOTE if v3mod.entry_state(d, r["m"])[1]]
        any_band = any(r["kind"][v] in ("direct", "suggestive") for v in VECTORS)
        if fired_demoted and not any_band and r["group"] not in seen:
            seen.add(r["group"])
            demoted_only.append((r, fired_demoted))
    for r, ds in demoted_only:
        if mode == "inputs":
            print(f"NEARMISS-INPUT line={line_of[r['ex_id']]} source={r['source']} view={r['view']} demoted_fired={ds}")
            for v in VECTORS:
                for d in ds:
                    base = re.match(r"[A-Z]{2}\d+", d).group(0)
                    if v != {"PH1a": "phishing", "IN6a": "influence_network", "IN1b": "influence_network",
                             "AL3": "action_lure", "SC8": "scam_commerce"}[d]:
                        continue
                    for l in v3mod.vec_block(r["user"], v).split("\n"):
                        if l.startswith(f"{base} "):
                            print(f"  {l[:220]}")
        else:
            print(f"NEARMISS-TARGET line={line_of[r['ex_id']]} demoted_fired={ds} decision={r['target']['decision']}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="full")
    ap.add_argument("--out", default=str(OUT_DIR / "release_v3_1"))
    ap.add_argument("--audit", choices=("inputs", "targets"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t3_tables, by_vector31, frame_name, rows, defect, citation_viol, idrows = build_rows(a.run)
    n_eval, n_eval_groups = assign_splits(rows)
    if a.audit:
        audit_dump(rows, a.audit, by_vector31)
        return

    # frozen release_v3 verification: files unchanged on disk, hashes recorded into this manifest
    v3_manifest = json.loads((V3_DIR / "manifest.json").read_text())
    for fname, want in v3_manifest["sha256"].items():
        got = sha256_file(V3_DIR / fname)
        assert got == want, f"frozen release_v3 file {fname} changed on disk"
    # authority check: recomputed v3 targets equal the frozen v3 assistant messages
    for sp in ("train", "validation"):
        frozen = [json.loads(l)["messages"][2]["content"] for l in open(V3_DIR / f"{sp}.jsonl")]
        mine = ordered(rows, sp)
        assert len(mine) == len(frozen)
        for i, (r, f) in enumerate(zip(mine, frozen), 1):
            assert json.dumps(r["t3"], ensure_ascii=False, separators=(",", ":")) == f, \
                f"recomputed v3 target drifts from frozen release_v3 at {sp} line {i}"

    by_split_src = {sp: Counter(r["source"] for r in rows if r["split"] == sp)
                    for sp in ("train", "validation", "final_eval")}
    by_split_view = {sp: Counter(r["view"] for r in rows if r["split"] == sp)
                     for sp in ("train", "validation", "final_eval")}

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

    group_split_blob = "\n".join(f"{r['group']}\t{r['split']}" for r in
                                 sorted(rows, key=lambda r: (r["group"], r["split"])))
    manifest = {
        "run": a.run, "seed": v2mod.SEED,
        "patch": {"over": "release_v3", "demoted_to_context_only": DEMOTE,
                  "ruling": "manager directive A, 9 Dec 2026: brand mention / sourcing share / "
                            "ClaimReview appearance / executable link / dormant-archive alone are "
                            "not vector evidence; positives retained only via other predicates; "
                            "demoted vectors fall to not_assessed unless the scoped-low rule passes",
                  "blocked_predicates": v3mod.BLOCKED},
        "frozen_release_v3": {"sha256": v3_manifest["sha256"],
                               "predicate_table_sha256": v3_manifest["predicate_table"]["sha256"],
                               "verified_unchanged_on_disk": True},
        "predicate_table": {"file": "agentshield/evidence/predicates_v3.yaml",
                            "sha256": sha256_file(TABLE_PATH), "version": "3-draft1 (patched in builder)"},
        "bands": {"direct": list(v3mod.DIRECT_BAND), "suggestive": list(v3mod.SUG_BAND),
                  "documented_low": list(v3mod.LOW_BAND)},
        "decision_rule": v3_manifest["decision_rule"],
        "group_split_sha256": hashlib.sha256(group_split_blob.encode()).hexdigest(),
        "splits": {sp: {"rows": sum(by_split_src[sp].values()),
                        "by_source": dict(sorted(by_split_src[sp].items())),
                        "views": dict(sorted(by_split_view[sp].items()))}
                   for sp in ("train", "validation", "final_eval")},
        "sha256": {f"{sp}.jsonl": sha256_file(out / f"{sp}.jsonl")
                   for sp in ("train", "validation", "final_eval")}}
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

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

    # split identity vs frozen release_v3: user streams byte-equal line by line (train/validation)
    identity = {}
    for sp in ("train", "validation"):
        v3rows = [json.loads(l) for l in open(V3_DIR / f"{sp}.jsonl")]
        mine = ordered(rows, sp)
        assert len(mine) == len(v3rows)
        drift = [i for i, (r, o) in enumerate(zip(mine, v3rows), 1) if r["user"] != o["messages"][1]["content"]]
        assert not drift, f"{sp}: user drift vs frozen v3 at {drift[:5]}"
        identity[sp] = True
    n_final = sum(1 for r in rows if r["split"] == "final_eval")
    assert len(rows) == 13919 and n_final == 2830 and n_eval_groups == 1759

    stats = {"rows": {"kept": len(rows), "final_eval_rows": n_final, "eval_groups": n_eval_groups},
             "citation_violations": citation_viol, "defects": defect,
             "scans_all_zero": True, "split_identity_v3": identity,
             "decisions": {}, "transition": {}, "support": {}, "ph_disjoint": {}, "lows": {}}
    for sp in ("train", "validation"):
        R = [r for r in rows if r["split"] == sp]
        stats["decisions"][sp] = dict(sorted(Counter(r["target"]["decision"] for r in R).items()))
        dec = Counter((r["t3"]["decision"], r["target"]["decision"]) for r in R)
        vec = Counter()
        for r in R:
            for v in VECTORS:
                vec[(v, r["k3"][v], r["kind"][v])] += 1
        stats["transition"][sp] = {"decision": {f"{o}->{n}": c for (o, n), c in sorted(dec.items())},
                                   "vector_band": {f"{v}|{o}->{n}": c for (v, o, n), c in sorted(vec.items())}}
    dec_all = Counter((r["t3"]["decision"], r["target"]["decision"])
                      for r in rows if r["split"] in ("train", "validation"))
    vec_all = Counter()
    for r in rows:
        if r["split"] in ("train", "validation"):
            for v in VECTORS:
                vec_all[(v, r["k3"][v], r["kind"][v])] += 1
    stats["transition"]["train+validation"] = {
        "decision": {f"{o}->{n}": c for (o, n), c in sorted(dec_all.items())},
        "vector_band": {f"{v}|{o}->{n}": c for (v, o, n), c in sorted(vec_all.items())}}
    # support by vector x grade (rows, groups, families, largest-family share) + lows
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
            tot = sum(drivers.values()) or 1
            stats["support"][sp][vec] = {"rows": dict(sorted(rows_k.items())),
                                        "groups": {k: len(groups_k[k]) for k in sorted(groups_k)},
                                        "families": len(drivers),
                                        "largest_family_share": round(max(drivers.values(), default=0) / tot, 4),
                                        "drivers": dict(sorted(drivers.items()))}
    for sp in ("train", "validation"):
        stats["lows"][sp] = {vec: sum(1 for r in rows if r["split"] == sp and r["kind"][vec] == "low")
                             for vec in VECTORS}
    # PH three disjoint row sets (deduplicated unique rows), on frozen v3 and on v3.1
    for label, kindkey, tgtkey in (("v3", "k3", "t3"), ("v3_1", "kind", "target")):
        sets = {"ph1a_only": 0, "ph1a_plus_other": 0, "other_only": 0}
        for r in rows:
            if r["split"] not in ("train", "validation") or r[kindkey]["phishing"] != "suggestive":
                continue
            inds = r[tgtkey]["phishing"]["indicators"]
            has_a, has_other = "PH1a" in inds, any(i != "PH1a" for i in inds)
            if has_a and has_other:
                sets["ph1a_plus_other"] += 1
            elif has_a:
                sets["ph1a_only"] += 1
            else:
                sets["other_only"] += 1
        stats["ph_disjoint"][label] = sets
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
