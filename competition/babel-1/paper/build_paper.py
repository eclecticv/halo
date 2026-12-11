"""Build the paper result tables and self-contained HTML."""
import argparse
import html
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE / "PAPER.md"
HTML_OUT = HERE / "paper.html"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
METRICS = [
    ("decision_accuracy", "Decision accuracy"), ("macro_f1", "Macro-F1"),
    ("schema_valid_rate", "Schema valid"), ("citation_valid_rate", "Citation valid"),
    ("mean_latency_ms", "Mean latency (ms)"), ("p50_latency_ms", "p50 (ms)"),
    ("p95_latency_ms", "p95 (ms)"), ("mean_ttft_ms", "Mean TTFT (ms)"),
    ("mean_output_tokens", "Mean output tokens"),
]
VECTORS = ("prompt_injection", "influence_network", "phishing", "action_lure", "scam_commerce")
FROZEN_PACKET_SHA256 = "0ccaea21700617a1d4fc4b57296cde6a1c2f223eb64f88ecd46f752550b27f28"
FROZEN_PACKET_COUNT = 40
UNMEASURED = """| Model | Advertised class | Loaded parameters | Decision accuracy | Macro-F1 | Schema valid | Citation valid | Mean latency (ms) | p50 (ms) | p95 (ms) | Mean TTFT (ms) | Mean output tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Not yet measured | — | — | — | — | — | — | — | — | — | — | — |

Observed and synthetic cohort metrics, per-vector support, and run-level timing: not yet measured."""
ROLES = {
    "babel": ("babel", "lora", "tuned", "adapter"),
    "base": ("qwen3.6-35b-a3b", "qwen3.6_35b_a3b"),
    "peer35": ("qwen3.5-35b-a3b", "qwen3.5_35b_a3b"),
    "peer30": ("qwen3-30b-a3b-instruct-2507", "qwen3_30b_a3b_instruct_2507"),
}


def measured_number(value, path):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{path} must be a finite measured number")
    return str(value)


def metric_value(record, *keys):
    sources = [record]
    if isinstance(record.get("metrics"), dict):
        sources.append(record["metrics"])
    for source in sources:
        for key in keys:
            if key in source:
                return source[key]
    return None


def ordered_models(models):
    if not isinstance(models, list) or len(models) != 4:
        raise ValueError("expected exactly four comparison models")
    result = {}
    for row in models:
        meta = row.get("model") if isinstance(row.get("model"), dict) else {}
        identity = " ".join(str(source.get(k, "")) for source in (row, meta)
                             for k in ("id", "model_id", "name", "checkpoint")).lower()
        hits = [role for role, names in ROLES.items() if any(name in identity for name in names)]
        if "babel" in hits and "base" in hits and any(x in identity for x in ROLES["babel"][1:]):
            hits.remove("base")
        if len(hits) != 1 or hits[0] in result:
            raise ValueError(f"cannot uniquely assign model role to {identity!r}")
        result[hits[0]] = row
    if set(result) != set(ROLES):
        raise ValueError(f"missing model roles: {sorted(set(ROLES) - set(result))}")
    return [(role, result[role]) for role in ROLES]


def render_tables(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    bench = data.get("benchmark", {})
    packet_hash = (bench.get("packet_hash") or bench.get("packets_sha256")
                   or bench.get("packet_sha256") or data.get("packets_sha256"))
    if not isinstance(packet_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", packet_hash):
        raise ValueError("benchmark needs a 64-character lowercase packet_hash")
    if packet_hash != FROZEN_PACKET_SHA256:
        raise ValueError("benchmark packet hash does not match the frozen evaluation manifest")
    packet_count = bench.get("packet_count", bench.get("count", data.get("packet_count")))
    if packet_count != FROZEN_PACKET_COUNT:
        raise ValueError("benchmark packet count does not match the 40-packet frozen evaluation")
    models = ordered_models(data.get("models"))
    head = "| Model | Advertised class | Loaded parameters | " + " | ".join(label for _, label in METRICS) + " |\n|---|---|---:|" + "|".join("---:" for _ in METRICS) + "|"
    rows = [head]
    vectors = ["| Model | Vector | Support | Decision accuracy | Macro-F1 | Citation valid | Unsafe go |", "|---|---|---:|---:|---:|---:|---:|"]
    cohorts = ["| Model | Cohort | Support | Decision accuracy | Macro-F1 |", "|---|---|---:|---:|---:|"]
    names = dict(zip(VECTORS, ("Prompt injection", "Influence network", "Phishing", "Action lure", "Scam commerce")))
    for _, model in models:
        model_meta = model.get("model") if isinstance(model.get("model"), dict) else {}
        label = str(model.get("id") or model.get("model_id") or model_meta.get("id")
                    or model_meta.get("model_id") or model.get("checkpoint"))
        model_class = next((source.get(key) for source in (model, model_meta)
                            for key in ("advertised_class", "model_class", "advertised_model_class")
                            if source.get(key)), None)
        loaded_parameters = next((source.get(key) for source in (model, model_meta)
                                  for key in ("loaded_parameter_count", "loaded_parameters", "actual_loaded_parameters")
                                  if source.get(key) is not None), None)
        if not isinstance(model_class, str) or not model_class:
            raise ValueError(f"{label}.advertised_class is missing")
        loaded = measured_number(loaded_parameters, f"{label}.loaded_parameter_count")
        metrics = model.get("metrics", {})
        values = [measured_number(metrics.get(key), f"{label}.metrics.{key}") for key, _ in METRICS]
        rows.append("| " + " | ".join((label, model_class, loaded, *values)) + " |")
        by_vector = model.get("by_vector", metrics.get("by_vector", {}))
        for vector in VECTORS:
            item = by_vector.get(vector)
            if not isinstance(item, dict):
                raise ValueError(f"{label}.by_vector.{vector} is missing")
            vals = [
                metric_value(item, "support", "n", "gold_support"),
                metric_value(item, "decision_accuracy", "accuracy"),
                metric_value(item, "macro_f1", "f1"),
                metric_value(item, "citation_valid_rate", "citation_valid"),
                metric_value(item, "unsafe_go_count", "unsafe_go", "unsafe_go_errors"),
            ]
            vals = [measured_number(value, f"{label}.{vector}[{i}]") for i, value in enumerate(vals)]
            vectors.append("| " + " | ".join((label, names[vector], *vals)) + " |")
        by_cohort = model.get("by_cohort", model.get("cohort_metrics", model.get("cohorts", metrics.get("by_cohort"))))
        if not isinstance(by_cohort, dict):
            raise ValueError(f"{label}.by_cohort is missing; observed and synthetic must be reported separately")
        for cohort in ("observed", "synthetic"):
            item = by_cohort.get(cohort)
            if not isinstance(item, dict):
                raise ValueError(f"{label}.by_cohort.{cohort} is missing")
            support = metric_value(item, "support", "n", "gold_support")
            acc = metric_value(item, "decision_accuracy", "accuracy")
            f1 = metric_value(item, "macro_f1", "f1")
            vals = [measured_number(value, f"{label}.by_cohort.{cohort}[{i}]") for i, value in enumerate((support, acc, f1))]
            cohorts.append("| " + " | ".join((label, cohort, *vals)) + " |")
    public_keys = (
        "packet_count", "packet_hash", "packets_sha256", "prompt_hash", "same_prompt_hash",
        "hardware", "backend", "dtype", "image", "max_new_tokens", "decoding",
        "output_token_budget", "seeds", "repeats", "warmup_runs", "measurement_method",
        "cold_start_excluded", "scorer_sha256", "scorer_rule", "cohorts",
    )
    summary = {key: bench[key] for key in public_keys if key in bench}
    detail = f"Packet-set SHA-256: {packet_hash}.\n\nBenchmark metadata: " + json.dumps(summary, sort_keys=True, separators=(",", ":")) + "\n\n" + "\n".join(vectors)
    detail += "\n\nObserved and synthetic cohorts\n\n" + "\n".join(cohorts)
    return "\n".join(rows), detail


def validate_development_results(data, failure_audit):
    """Reject anything that does not match the recorded v5 development qualification."""
    if data.get("schema") != "babel.qualification-summary/1":
        raise ValueError("unexpected development qualification schema")
    if data.get("risk_packets") != 44 or data.get("general_prompts") != 100:
        raise ValueError("expected the frozen 44-case development panel and 100-item general panel")
    scope = str(data.get("panel_scope", "")).lower()
    if "19observed weak-policy plus25synthetic" not in scope:
        raise ValueError("44-case panel must be identified as 19 observed weak-policy plus 25 synthetic")
    if "not independently adjudicated real-world accuracy" not in scope:
        raise ValueError("panel scope must disclaim independent real-world accuracy")
    if data.get("seeds") != [42] or data.get("greedy") is not True:
        raise ValueError("development measurements must retain the recorded greedy seed 42")

    checks = data.get("gate_checks", {})
    expected_checks = {
        "macro_f1_improved": True,
        "decision_accuracy_not_worse": False,
        "schema_validity_not_worse": True,
        "unsafe_go_not_worse": True,
        "general_score_not_worse": True,
    }
    if any(checks.get(key) is not expected for key, expected in expected_checks.items()):
        raise ValueError("development gate checks do not match the predeclared decision gate")
    if data.get("status") != "NOT_QUALIFIED":
        raise ValueError("failing the predeclared decision gate cannot be labelled qualified")

    for side in ("base", "tuned"):
        metrics = data.get(side, {}).get("metrics", {})
        general = data.get(side, {}).get("general", {})
        if metrics.get("n") != 44 or general.get("n") != 100:
            raise ValueError(f"{side} does not contain all frozen development and general cases")
        if metrics.get("invalid_schema_count") != 0 or metrics.get("truncated_rate") != 0:
            raise ValueError(f"{side} has invalid or truncated outputs not described by this report")
    base, tuned = data["base"]["metrics"], data["tuned"]["metrics"]
    if round(base["decision_accuracy"] * 44) != 33 or round(tuned["decision_accuracy"] * 44) != 32:
        raise ValueError("raw decision results do not match the 33/44 to 32/44 gate failure")
    if not tuned["macro_f1"] > base["macro_f1"]:
        raise ValueError("reported macro-F1 must improve over base")
    if not tuned["unsafe_go_errors"] < base["unsafe_go_errors"]:
        raise ValueError("unsafe-go count must match the recorded reduction")
    if data["base"]["general"].get("correct") != 69 or data["tuned"]["general"].get("correct") != 72:
        raise ValueError("general panel counts do not match the measured 69/100 and 72/100")
    for vector in VECTORS:
        base_f1 = base.get("by_vector", {}).get(vector, {}).get("macro_f1")
        tuned_f1 = tuned.get("by_vector", {}).get(vector, {}).get("macro_f1")
        measured_number(base_f1, f"base.by_vector.{vector}.macro_f1")
        measured_number(tuned_f1, f"tuned.by_vector.{vector}.macro_f1")
    if not tuned["by_vector"]["action_lure"]["macro_f1"] < base["by_vector"]["action_lure"]["macro_f1"]:
        raise ValueError("action-lure regression must be retained in the development result")

    precision = data.get("citation_support_precision", {})
    for side, cited, supported in (("base", 1084, 31), ("tuned", 24, 19)):
        item = precision.get(side, {})
        if item.get("cited") != cited or item.get("gold_supported") != supported:
            raise ValueError("citation precision counts do not match the scored outputs")
        if round(item.get("precision", -1) * cited) != supported:
            raise ValueError("citation precision is inconsistent with its count")
    if round(base["citation_supported_rate"] * 44) != 29 or round(tuned["citation_supported_rate"] * 44) != 19:
        raise ValueError("supported-citation packet coverage must be 29/44 and 19/44")

    paired = data.get("paired_warm_latency", {})
    models = paired.get("models", {})
    if paired.get("n") != 40 or any(side not in models for side in ("base", "tuned")):
        raise ValueError("paired latency must use the recorded 40 warm packets")
    if not models["base"].get("mean_output_tokens", 0) > models["tuned"].get("mean_output_tokens", 0):
        raise ValueError("latency interpretation must disclose unequal answer lengths")

    if failure_audit.get("status") != "CPU-only exploratory failure analysis; no gate change":
        raise ValueError("failure audit must remain exploratory and cannot change the gate")
    if failure_audit.get("tuned_decision_policy_contradictions") != 0:
        raise ValueError("unexpected policy contradiction count in the failure audit")
    if len(failure_audit.get("unsafe_cases", [])) != tuned["unsafe_go_errors"]:
        raise ValueError("failure audit must enumerate all five tuned unsafe-go cases")
    if "All five unsafe-go cases" not in failure_audit.get("finding", ""):
        raise ValueError("failure audit finding does not match its case list")


def validate_native_training(prepared, training, trainer_state):
    if prepared.get("snapshot") != "4f53b6bca27940b0" or prepared.get("input_version") != "visible-storefront-v5":
        raise ValueError("prepared snapshot is not the v5 qualification snapshot")
    if prepared.get("train_rows") != 17805 or prepared.get("risk_rows_kept") != 10994:
        raise ValueError("prepared training row counts do not match the v5 snapshot")
    if prepared.get("replay_rows_selected") != 6811 or prepared.get("development_is_not_final_benchmark") is not True:
        raise ValueError("prepared replay or development designation is inconsistent")
    if training.get("snapshot") != prepared["snapshot"] or training.get("training_exit_code") != 0:
        raise ValueError("native training record does not show successful training on this snapshot")
    if training.get("steps_requested") != 200 or training.get("logged_steps") != 200:
        raise ValueError("native training record does not show the completed 200-step run")
    if trainer_state.get("global_step") != 200 or trainer_state.get("max_steps") != 200:
        raise ValueError("exported trainer state is not the completed step-200 checkpoint")


def render_development_results(results_path, failure_path):
    data = json.loads(results_path.read_text(encoding="utf-8"))
    failure = json.loads(failure_path.read_text(encoding="utf-8"))
    validate_development_results(data, failure)
    base, tuned = data["base"]["metrics"], data["tuned"]["metrics"]
    citation = data["citation_support_precision"]
    vector_labels = dict(zip(VECTORS, ("Prompt injection", "Influence network", "Phishing", "Action lure", "Scam commerce")))
    vector_rows = ["| Vector | Base macro-F1 | Trained v5 macro-F1 |", "|---|---:|---:|"]
    vector_rows.extend(
        f"| {vector_labels[vector]} | {base['by_vector'][vector]['macro_f1']:.4f} | {tuned['by_vector'][vector]['macro_f1']:.4f} |"
        for vector in VECTORS
    )
    primary = f"""| Measure | Untouched base | Trained v5 |
|---|---:|---:|
| Five-vector macro-F1 | {base['macro_f1']:.10f} | {tuned['macro_f1']:.10f} |
| Raw decision accuracy | {round(base['decision_accuracy'] * 44)}/44 ({base['decision_accuracy']:.1%}) | {round(tuned['decision_accuracy'] * 44)}/44 ({tuned['decision_accuracy']:.1%}) |
| Unsafe `go` errors | {base['unsafe_go_errors']} | {tuned['unsafe_go_errors']} |
| General-policy score | {data['base']['general']['correct']}/100 | {data['tuned']['general']['correct']}/100 |
| Schema-valid outputs | {round(base['schema_valid_rate'] * 44)}/44 | {round(tuned['schema_valid_rate'] * 44)}/44 |
| Gold-supported citation precision | {citation['base']['gold_supported']}/{citation['base']['cited']} ({citation['base']['precision']:.1%}) | {citation['tuned']['gold_supported']}/{citation['tuned']['cited']} ({citation['tuned']['precision']:.1%}) |
| Packets with a supported citation | {round(base['citation_supported_rate'] * 44)}/44 | {round(tuned['citation_supported_rate'] * 44)}/44 |
| Mean tokens on shared warm packets | {data['paired_warm_latency']['models']['base']['mean_output_tokens']:.1f} | {data['paired_warm_latency']['models']['tuned']['mean_output_tokens']:.1f} |
| Mean generation time on shared warm packets | {data['paired_warm_latency']['models']['base']['mean_generation_seconds']:.2f} s | {data['paired_warm_latency']['models']['tuned']['mean_generation_seconds']:.2f} s |"""
    if round(base["decision_accuracy"] * 44) != 33 or round(tuned["decision_accuracy"] * 44) != 32:
        raise ValueError("displayed raw decision results changed")
    detail = f"""**Verdict: NOT QUALIFIED.** The predeclared no-regression gate requires raw decision accuracy not to fall. It fell from 33/44 to 32/44, so this checkpoint fails that gate despite the macro-F1 increase. No post-hoc policy correction changes the result.

The panel is development policy agreement: 19 observed weak-policy cases plus 25 synthetic fixtures. It is not fresh independent real-world accuracy. The policy-derived gold labels are a distillation target; these measurements do not show value beyond the rule engine that produced those labels.

The tuned system cited fewer indicators. Gold-supported citation precision rose from {citation['base']['gold_supported']}/{citation['base']['cited']} to {citation['tuned']['gold_supported']}/{citation['tuned']['cited']}, while packet coverage fell from 29/44 to 19/44. Support means agreement with recorded indicator support, not independent verification of a claim or source.

The separate CPU-only failure audit found five tuned unsafe-go cases with visible policy cues and the same all-negative, no-citation output. It found no contradiction between the existing predicted bands and the decision rule. This is an exploratory failure analysis, not a gate change or a validated causal explanation.

On the same 40 warm packets, the shorter tuned answers averaged 153.3 tokens versus 420.3 for base. The observed completion-time reduction therefore cannot be called equivalent-length latency improvement or hardware throughput acceleration. The paired sample also excludes cold starts.

Per-vector macro-F1 is shown below. Action-lure regressed. Small support, especially two positive action-lure examples, makes these vector estimates fragile.

{chr(10).join(vector_rows)}"""
    return primary, detail


def replace_results(markdown, primary, detail):
    if markdown.count(START) != 1 or markdown.count(END) != 1:
        raise ValueError("PAPER.md must contain exactly one result marker pair")
    replacement = START + "\n\n" + primary + "\n\n" + detail + "\n\n" + END
    return re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _: replacement, markdown, count=1, flags=re.S)


def inline(text):
    text = html.escape(text, quote=True)
    tick = chr(96)
    text = re.sub(tick + r"([^" + tick + r"]+)" + tick, r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^ )]+)\)", r'<a href="\2" rel="noreferrer">\1</a>', text)
    return text


def markdown_html(markdown):
    out, lines, i = [], markdown.splitlines(), 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("<!-- RESULTS:"):
            i += 1
            continue
        if s.startswith("|"):
            table = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    table.append(cells)
                i += 1
            if table:
                out.append('<div class="table-wrap"><table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in table[0]) + "</tr></thead><tbody>")
                out.extend("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in table[1:])
                out.append("</tbody></table></div>")
            continue
        if s.startswith("#"):
            n = len(s) - len(s.lstrip("#"))
            out.append(f"<h{min(n, 6)}>{inline(s[n:].strip())}</h{min(n, 6)}>")
            i += 1
            continue
        if s.startswith("> "):
            out.append(f"<blockquote>{inline(s[2:])}</blockquote>")
            i += 1
            continue
        if s.startswith(("- ", "* ")):
            items = []
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ")):
                items.append(lines[i].strip()[2:])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue
        if re.match(r"^\d+\. ", s):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i].strip()):
                items.append(re.sub(r"^\d+\. ", "", lines[i].strip()))
                i += 1
            out.append("<ol>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ol>")
            continue
        para = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].lstrip().startswith(("#", ">", "|", "- ", "* ")):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + inline(" ".join(para)) + "</p>")
    return "\n".join(out)


def make_html(markdown):
    body = markdown_html(markdown)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light"><title>BABEL-1 technical paper</title>
<style>
:root{{--paper:#fbfaf6;--ink:#20241f;--line:#d9ddd4;--green:#285c47;--wash:#edf2eb;--orange:#aa562d;--measure:#f4eadc}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.68 Georgia,"Iowan Old Style","Palatino Linotype",serif}}
.mast{{background:var(--green);color:white;padding:18px max(24px,calc((100vw - 1080px)/2));font:600 12px/1.3 ui-sans-serif,system-ui;letter-spacing:.16em;text-transform:uppercase}}
main{{max-width:980px;margin:auto;padding:74px 30px 100px}}h1,h2,h3{{font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;line-height:1.17;letter-spacing:-.035em}}
h1{{font-size:clamp(2.7rem,7vw,5.1rem);max-width:850px;margin:22px 0 24px;color:#1c3329}}h2{{font-size:2rem;margin:66px 0 22px;padding-top:20px;border-top:1px solid var(--line)}}h3{{font-size:1.3rem;margin:38px 0 12px;color:var(--green)}}
p{{max-width:75ch;margin:0 0 19px}}a{{color:#175c48;text-decoration-thickness:1px;text-underline-offset:3px}}code{{font:.88em ui-monospace,Menlo,monospace;background:#f0f1ec;padding:.1em .28em;border-radius:3px;overflow-wrap:anywhere}}
blockquote{{max-width:76ch;background:var(--measure);border-left:4px solid var(--orange);margin:28px 0;padding:18px 22px;font:500 15px/1.65 ui-sans-serif,system-ui}}
ul,ol{{max-width:76ch;padding-left:1.4em;margin:10px 0 24px}}li{{padding-left:.25em;margin:0 0 9px}}.table-wrap{{overflow-x:auto;margin:20px 0 30px;border:1px solid var(--line);border-radius:7px;background:white}}
table{{border-collapse:collapse;width:100%;min-width:680px;font:13px/1.5 ui-sans-serif,system-ui}}th{{background:var(--wash);color:#243b30;text-align:left}}th,td{{padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top}}tr:last-child td{{border:0}}tbody tr:nth-child(even){{background:#fafbf8}}
@media(max-width:620px){{main{{padding:42px 20px 70px}}h2{{font-size:1.65rem;margin-top:48px}}}}
@media print{{body{{background:white;font-size:10.5pt}}main{{max-width:none;padding:0}}.mast{{padding:12px 0;background:white;color:var(--green);border-bottom:1px solid var(--line)}}h2{{break-before:auto;break-after:avoid;margin-top:24px}}h3{{break-after:avoid}}table{{font-size:8pt;min-width:0}}.table-wrap{{overflow:visible;border-radius:0}}a{{color:inherit;text-decoration:none}}}}
</style></head><body><div class="mast">And/or Labs <span style="float:right">Technical paper · internal draft</span></div><main>{body}</main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "results" / "benchmark-results.json")
    parser.add_argument("--development-results", type=Path)
    parser.add_argument("--failure-audit", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--training-record", type=Path)
    parser.add_argument("--trainer-state", type=Path)
    parser.add_argument("--draft", action="store_true", help="allow explicit unmeasured placeholder when result JSON is absent")
    args = parser.parse_args()
    markdown = PAPER.read_text(encoding="utf-8")
    development_args = (args.development_results, args.failure_audit, args.prepared,
                        args.training_record, args.trainer_state)
    if any(development_args):
        if not all(development_args):
            raise SystemExit("Development rendering requires --development-results, --failure-audit, --prepared, --training-record and --trainer-state")
        primary, detail = render_development_results(args.development_results, args.failure_audit)
        validate_native_training(
            json.loads(args.prepared.read_text(encoding="utf-8")),
            json.loads(args.training_record.read_text(encoding="utf-8")),
            json.loads(args.trainer_state.read_text(encoding="utf-8")),
        )
        markdown = replace_results(markdown, primary, detail)
    elif args.results.exists():
        primary, detail = render_tables(args.results)
        markdown = replace_results(markdown, primary, detail)
    elif not args.draft:
        raise SystemExit(f"No measured result file: {args.results}. Use --draft for the unmeasured internal draft.")
    else:
        markdown = replace_results(markdown, UNMEASURED.split("\n\n", 1)[0], UNMEASURED.split("\n\n", 1)[1])
    PAPER.write_text(markdown, encoding="utf-8")
    HTML_OUT.write_text(make_html(markdown), encoding="utf-8")
    print(f"Wrote {PAPER}")
    print(f"Wrote {HTML_OUT}")


if __name__ == "__main__":
    main()
