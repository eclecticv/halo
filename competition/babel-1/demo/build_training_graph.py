"""Build the demo's partial shared-infrastructure graph from original training observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def build(source_path: Path, corpus_path: Path) -> dict:
    evidence_dir = source_path.parent.parent
    sys.path.insert(0, str(evidence_dir))
    import corpus
    import render_evidence

    all_records = load_records(source_path)
    train_records = [row for row in all_records if (row.get("meta") or {}).get("split") == "train"]
    by_registrable: dict[str, list[dict]] = defaultdict(list)
    registrable_by_id = {}
    keys_by_id = {}
    sites_by_key: dict[str, set[str]] = defaultdict(set)
    for row in train_records:
        registrable = row.get("registrable") or row.get("id")
        if not isinstance(registrable, str) or not registrable:
            continue
        row_id = row.get("id")
        if not isinstance(row_id, str) or not row_id:
            continue
        by_registrable[registrable].append(row)
        registrable_by_id[row_id] = registrable
        keys = corpus.share_keys(row)
        keys_by_id[row_id] = keys
        for key in keys:
            sites_by_key[key].add(registrable)

    max_share = corpus.MAX_SHARE
    eligible: list[tuple[str, list[str]]] = []
    for key, registrables in sites_by_key.items():
        if not key.startswith("bundle:") or not 2 <= len(registrables) <= 7 or len(registrables) > max_share:
            continue
        members = sorted(registrables)
        if all(any((row.get("commerce") or {}).get("storefront") is True for row in by_registrable[site]) for site in members):
            eligible.append((key, members))
    if not eligible:
        raise ValueError("no observed shared bundle connects 2–7 training storefronts")

    key, member_sites = min(eligible, key=lambda item: (abs(len(item[1]) - 3), item[0]))
    selected = []
    for site in member_sites:
        candidates = by_registrable[site]
        selected.append(min(candidates, key=lambda row: (not ((row.get("commerce") or {}).get("storefront") is True), row["id"])))

    train_links: dict[str, dict[str, int]] = {}
    for row in selected:
        site = registrable_by_id[row["id"]]
        totals: dict[str, set[str]] = defaultdict(set)
        for shared_key in keys_by_id[row["id"]]:
            linked_sites = sites_by_key[shared_key]
            if len(linked_sites) > max_share:
                continue
            others = linked_sites - {site}
            if not others:
                continue
            kind = "tracking_id" if shared_key.startswith("id:") else shared_key.split(":", 1)[0]
            totals[kind].update(others)
        train_links[row["id"]] = {f"n_sites_sharing_{kind}": len(sites) for kind, sites in totals.items()}

    evidence_parts = []
    observations = []
    for index, row in enumerate(selected, 1):
        rendered_record = dict(row)
        rendered_record["links"] = train_links[row["id"]]
        rendered = render_evidence.render(rendered_record)
        if "CX2 commerce.storefront:" not in rendered:
            value = "yes" if (row.get("commerce") or {}).get("storefront") is True else "no"
            rendered += f"\nCX2 commerce.storefront: {value} [src: commerce observation]"
        evidence_parts.append(("\n\n## Additional observed site record\n" if index > 1 else "") + rendered)
        observations.append({
            "id": row["id"],
            "domain": row.get("domain") or registrable_by_id[row["id"]],
            "collected_at": row.get("collected_at"),
            "source": (row.get("meta") or {}).get("source"),
        })

    identifier_digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    infra_id = "infra:sha256:" + identifier_digest[:16]
    sites = [registrable_by_id[row["id"]] for row in selected]
    nodes = [{"id": "site:" + site, "label": site} for site in sites]
    nodes.append({"id": infra_id, "label": "Bundle fingerprint · " + identifier_digest[:12]})
    edges = [{
        "source": "site:" + site,
        "target": infra_id,
        "label": "same observed first-party bundle",
        "evidence_id": "SC5",
    } for site in sites]
    caveat = (
        "Observed TRAINING example; partial subgraph for one bundle fingerprint. SC5's count aggregates "
        "training-partition sites sharing any observed bundle with each record. Shared code can reflect "
        "common software or templates and is not proof of malicious coordination."
    )
    return {
        "examples": [{
            "id": "training-shared-bundle-observations",
            "title": "Observed shared bundle across training sites",
            "description": caveat,
            "evidence": "".join(evidence_parts),
            "provenance": {
                "dataset": source_path.name,
                "source_partition": "train",
                "training_observation_count": len(train_records),
                "source_sha256": sha256(source_path),
                "corpus_aggregate_file": corpus_path.name,
                "corpus_aggregate_sha256": sha256(corpus_path),
                "infrastructure_key": "bundle fingerprint sha256:" + identifier_digest,
                "observations": observations,
                "selection": "Shared bundle keys are taken from corpus.share_keys; groups over corpus.MAX_SHARE are excluded. Counts rendered into evidence are recomputed over training-partition records only.",
            },
            "graph": {
                "nodes": nodes,
                "edges": edges,
            },
        }],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Original evidence JSONL")
    parser.add_argument("--corpus", type=Path, required=True, help="Corpus aggregate JSONL, recorded for provenance")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("training_graph_examples.json"))
    args = parser.parse_args()
    result = build(args.source, args.corpus)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    example = result["examples"][0]
    print(f"wrote {args.output}: {len(example['graph']['nodes'])} nodes, {len(example['graph']['edges'])} edges")


if __name__ == "__main__":
    main()
