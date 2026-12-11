"""Original forensic target policy with storefront eligibility and visible citation IDs."""
import re

import render_release_v2 as masking
import render_release_v3 as predicates
import render_release_v3_1 as eligibility
from signatures import SIG, get
from render_evidence import SYSTEM as _legacy_system

SYSTEM = _legacy_system.replace(
    "give a calibrated probability RANGE",
    "give an evidence-grounded risk RANGE (heuristic, not empirically calibrated)",
).replace(
    "no_go if any p_low >= 0.70; otherwise caution if any p_high >= 0.50; otherwise go.",
    "no_go if any assessed p_low >= 0.70; otherwise caution if any assessed p_high >= 0.50 "
    "or any vector is not_assessed; otherwise go.",
)

_by_vector = eligibility.load_tables()[1][3]
_citation_ids = {}
for _vector, _entries in _by_vector.items():
    _visible = {indicator[0] for indicator in SIG[_vector]}
    _citation_ids[_vector] = {}
    for _entry in _entries:
        _source_id = _entry["id"]
        if _source_id in _visible:
            _citation_ids[_vector][_source_id] = _source_id
        else:
            _match = re.fullmatch(r"([A-Z]{2}\d+)[a-z]", _source_id)
            if _match is None or _match.group(1) not in _visible:
                raise ValueError(f"Predicate {_source_id} has no explicit visible indicator")
            _citation_ids[_vector][_source_id] = _match.group(1)

_clone_entry = next(entry for entry in _by_vector["scam_commerce"] if entry["id"] == "SC5a")
if _clone_entry["permitted_combinations"]:
    raise ValueError("SC5a joint rules require a storefront-eligibility review")
_nonstore_by_vector = dict(_by_vector)
_nonstore_by_vector["scam_commerce"] = [
    dict(entry, grade="context_only") if entry["id"] == "SC5a" else entry
    for entry in _by_vector["scam_commerce"]
]


def build_target(record, view="full"):
    """Return a five-vector target and band kinds, using only the masked model evidence."""
    masked = masking.masked_record(record, view)
    by_vector = _by_vector if get(masked, "commerce.storefront") is True else _nonstore_by_vector
    target, kinds = predicates.v3_target(masked, view, by_vector)
    for vector in predicates.VECTORS:
        target[vector]["indicators"] = list(dict.fromkeys(
            _citation_ids[vector][source_id] for source_id in target[vector]["indicators"]
        ))
    return target, kinds
