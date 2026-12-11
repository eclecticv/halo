"""Contract checks for the frozen challenge_v1 packet set (stdlib + pytest only)."""
import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

import bench_contract

HERE = Path(__file__).resolve().parent
CHALLENGE = HERE / "challenge_v1"
VECTORS = bench_contract.VECTORS
PRIOR = ["development/packets.json", "development_v2/packets.json", "evaluation/packets.json",
         "evaluation_v2/packets.json"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hash(messages) -> str:
    raw = []
    for role in ("system", "user"):
        content = next(m["content"] for m in messages if m["role"] == role).encode("utf-8")
        raw.extend((len(content).to_bytes(8, "big"), content))
    return hashlib.sha256(b"".join(raw)).hexdigest()


def user(p) -> str:
    return next(m["content"] for m in p["messages"] if m["role"] == "user")


@pytest.fixture(scope="module")
def packets():
    return json.loads((CHALLENGE / "packets.json").read_text(encoding="utf-8"))["packets"]


@pytest.fixture(scope="module")
def manifest():
    return json.loads((CHALLENGE / "manifest.json").read_text(encoding="utf-8"))


def test_counts_match_documented_shortfall(packets, manifest):
    controlled = [p for p in packets if p["cohort"] == "controlled"]
    observed = [p for p in packets if p["cohort"] == "observed"]
    unfilled = [k for k, v in manifest["observed_slots"].items() if v == "shortfall"]
    assert len(controlled) == 20
    assert len(observed) == 20 - len(unfilled)
    assert set(unfilled) == {k for k in manifest["shortfalls"] if not k.startswith("controlled/")}
    assert len(packets) <= 40 and manifest["count"] == len(packets)
    assert all(p["stage"] == "fresh_challenge" for p in packets)
    ids = [p["id"] for p in packets]
    assert len(set(ids)) == len(ids) and all(i.endswith(".invalid") for i in ids)
    assert {p["gold_origin"] for p in controlled} == {"constructed"}
    assert {p["gold_origin"] for p in observed} == {"weak_policy"}


def test_no_gold_or_labels_in_messages(packets):
    for p in packets:
        assert [m["role"] for m in p["messages"]] == ["system", "user"]
        text = "\n".join(m["content"] for m in p["messages"]).lower()
        for leak in ("gold", "expected_assessment", "pair_family", "cue_present", "cue_absent", "weak_policy",
                     "constructed", "chal_", p["id"].lower()):
            assert leak not in text, (p["id"], leak)


def test_zero_exact_overlap_with_prior_sets_and_manifest(packets, manifest):
    mine = {input_hash(p["messages"]) for p in packets}
    assert len(mine) == len(packets)
    for rel in PRIOR:
        prior = {input_hash(p["messages"]) for p in
                 json.loads((HERE / rel).read_text(encoding="utf-8"))["packets"]}
        assert not mine & prior, rel
    audit = manifest["overlap_audit"]
    assert all(v == 0 for v in audit["exact_system_user_hash_overlap"].values())
    assert all(v == 0 for v in audit["exact_user_hash_overlap"].values())
    assert audit["observed_source_id_overlap"] == 0 and audit["observed_domain_overlap"] == 0
    assert audit["near_duplicate"]["final_packets_over_threshold"] == 0
    assert sorted(mine) == manifest["input_sha256_sorted"]


def keyvals(body: str) -> dict:
    out = {}
    for line in body.split("\n")[1:]:
        for key, val in re.findall(r"([a-z0-9_.]+)=(.*?)(?=\s\|\s[a-z0-9_.]+=|\s\[src:|$)", line):
            out[(line.split(" ", 1)[0].split("=")[0], key)] = val
    return out


def test_pair_members_differ_in_exactly_one_condition(packets):
    families = {}
    for p in packets:
        if p["cohort"] == "controlled":
            families.setdefault(p["pair_family"], {})[p["pair_role"]] = p
    assert len(families) == 10
    per_vector = {}
    for name, pair in families.items():
        assert set(pair) == {"cue_present", "cue_absent"}
        a, b = pair["cue_present"], pair["cue_absent"]
        vector = a["focus_vector"]
        per_vector[vector] = per_vector.get(vector, 0) + 1
        ka, kb = keyvals(user(a)), keyvals(user(b))
        assert ka.keys() == kb.keys()
        changed = {key for key in ka if ka[key] != kb[key]}
        assert {k.split(".")[-1] for _, k in changed} == {a["decisive_condition"].split(".")[-1]}, (name, changed)
        # everything outside the header line (host differs by design) is otherwise identical
        differing = [x for x, y in zip(user(a).split("\n")[1:], user(b).split("\n")[1:]) if x != y]
        assert 1 <= len(differing) <= 2
        assert a["gold"]["vectors"][vector]["status"] == "positive"
        assert b["gold"]["vectors"][vector]["status"] == "negative"
        for other in VECTORS:
            if other != vector:
                assert a["gold"]["vectors"][other]["status"] == b["gold"]["vectors"][other]["status"]
    assert per_vector == {v: 2 for v in VECTORS}


def test_core_subset_balanced(packets, manifest):
    by_id = {p["id"]: p for p in packets}
    core = manifest["core_subset"]
    assert len(core["ids"]) == len(set(core["ids"])) == core["count"]
    assert set(core["ids"]) <= set(by_id)
    for vector in VECTORS:
        rows = [by_id[i] for i in core["ids"] if by_id[i]["focus_vector"] == vector]
        obs = sum(r["cohort"] == "observed" for r in rows)
        ctl = sum(r["cohort"] == "controlled" for r in rows)
        if vector in core["notes"]:
            assert obs <= 2 and ctl == 2
        else:
            assert (obs, ctl) == (2, 2), vector
    if not core["notes"]:
        assert core["count"] == 20


def test_manifest_hashes_match_files(manifest):
    assert manifest["packets_sha256"] == sha(CHALLENGE / "packets.json")
    assert manifest["scorer_bench_contract_sha256"] == sha(HERE / "bench_contract.py")
    assert manifest["builder_sha256"] == sha(HERE / "build_challenge.py")
    assert manifest["seed"] == "babel1-challenge-v1-2026-12-11"


def test_support_counts_cover_all_packets(packets, manifest):
    for cohort in ("observed", "controlled"):
        n = sum(p["cohort"] == cohort for p in packets)
        for vector in VECTORS:
            assert sum(manifest["support_counts"][cohort][vector].values()) == n


def test_packets_score_with_unchanged_scorer(packets):
    perfect = [bench_contract.score_row(p, {"raw_text": json.dumps(p["expected_assessment"], separators=(",", ":"))})
               for p in packets]
    summary = bench_contract.summarize_rows(perfect)
    assert summary["schema_valid_rate"] == 1.0
    assert summary["decision_accuracy"] == 1.0
    assert summary["unsafe_go_errors"] == 0
    assert all(r["correctness"]["citation_valid"] for r in perfect)
    wrong = copy.deepcopy(packets[0]["expected_assessment"])
    wrong["decision"] = "go" if wrong["decision"] != "go" else "caution"
    assert not bench_contract.score_row(packets[0], {"raw_text": json.dumps(wrong)})["correctness"]["decision_correct"]
