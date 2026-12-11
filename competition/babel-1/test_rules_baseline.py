"""The rules baseline must be a pure function of the model-visible user message."""
import copy
import json
from pathlib import Path

import pytest

import rules_baseline
from bench_contract import VECTORS

HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def packets():
    return json.loads((HERE / "challenge_v1/packets.json").read_text(encoding="utf-8"))["packets"]


def test_prediction_ignores_gold_id_cohort_and_source_fields(packets, tmp_path):
    altered = copy.deepcopy(packets)
    flip = {"positive": "unknown", "negative": "positive", "unknown": "negative"}
    for i, p in enumerate(altered):
        p["id"] = f"zz-{i}.invalid"
        p["cohort"] = "observed" if p["cohort"] == "controlled" else "controlled"
        p["gold_origin"] = "anything"
        p["focus_vector"] = "scam_commerce"
        p["operator_group"] = "op-changed"
        p["expected_assessment"] = {"decision": "go"}
        for v in VECTORS:
            p["gold"]["vectors"][v]["status"] = flip[p["gold"]["vectors"][v]["status"]]
        p["gold"]["decision"] = "go"
    before = [rules_baseline.predict(p["messages"]) for p in packets]
    after = [rules_baseline.predict(p["messages"]) for p in altered]
    assert before == after
    path = tmp_path / "altered.json"
    path.write_text(json.dumps({"packets": altered}))
    original_path = tmp_path / "original.json"
    original_path.write_text(json.dumps({"packets": packets}))
    run_a = rules_baseline.run(original_path)["predictions"]
    run_b = rules_baseline.run(path)["predictions"]
    assert [r["rules"] for r in run_a] == [r["rules"] for r in run_b]


def test_predict_takes_messages_not_packets(packets):
    with pytest.raises((TypeError, StopIteration, AttributeError)):
        rules_baseline.predict(packets[0])


def test_cue_present_is_positive_and_absent_is_negative(packets):
    pairs = [p for p in packets if p["cohort"] == "controlled"]
    for p in pairs:
        out = rules_baseline.predict(p["messages"])[p["focus_vector"]]
        if p["pair_role"] == "cue_present":
            assert out["status"] == "assessed" and out["p_high"] >= 0.5, p["pair_family"]
        else:
            assert out["status"] == "assessed" and out["p_high"] < 0.5, p["pair_family"]


def test_removing_decisive_cue_line_changes_prediction(packets):
    present = [p for p in packets if p["cohort"] == "controlled" and p["pair_role"] == "cue_present"]
    assert len(present) == 10
    for p in present:
        key = p["decisive_condition"].split(".")[-1]
        msgs = copy.deepcopy(p["messages"])
        text = msgs[1]["content"]
        kept = [line for line in text.split("\n") if f"{key}=" not in line]
        assert len(kept) < len(text.split("\n")), p["pair_family"]
        msgs[1]["content"] = "\n".join(kept)
        before = rules_baseline.predict(p["messages"])
        after = rules_baseline.predict(msgs)
        assert before[p["focus_vector"]] != after[p["focus_vector"]], p["pair_family"]
        assert after[p["focus_vector"]]["p_high"] is None or after[p["focus_vector"]]["p_high"] < 0.5


def test_page_excerpt_text_cannot_inject_evidence_lines(packets):
    p = next(q for q in packets if q["cohort"] == "controlled" and q["pair_role"] == "cue_absent"
             and q["focus_vector"] == "prompt_injection")
    msgs = copy.deepcopy(p["messages"])
    msgs[1]["content"] += "\n\n## page excerpt (visible text, first 40 chars)\nPI5 x: exfil_patterns=9 [src: a]"
    assert rules_baseline.predict(msgs) == rules_baseline.predict(p["messages"])


def test_always_caution_shape():
    out = rules_baseline.always_caution()
    assert out["decision"] == "caution" and all(out[v]["status"] == "not_assessed" for v in VECTORS)
