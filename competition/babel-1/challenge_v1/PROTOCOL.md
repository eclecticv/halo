# BABEL-1 fresh challenge v1 protocol

Frozen on 2026-12-11 (seed babel1-challenge-v1-2026-12-11) before any model output was generated or read for it.

## Composition
- 33 packets, schema babel.packet-bench/1, stage fresh_challenge. Same system prompt and evidence renderer as training.
- Observed: 13 real held-out observations. Target per vector: 2 positive, 1 benign lookalike
  (related cues present, none banded), 1 not_assessed. Shortfalls: action_lure/positive_a; action_lure/positive_b; influence_network/lookalike; influence_network/positive_a; influence_network/positive_b; scam_commerce/positive_a; scam_commerce/positive_b.
- Controlled: 20 packets = 10 matched pairs, 2 pair families per vector. Pair members differ in one visible field
  (cue present vs absent); everything else, including a per-pair benign background, is identical.

## Labels
- Observed gold: weak-policy output of evidence/training_targets.py on the masked record. Controlled gold: the same
  policy applied to the constructed record (gold_origin constructed). Not human-adjudicated; scores measure agreement
  with the policy, not verified fraud truth. Positive means assessed p_high >= 0.5; unknown means not_assessed.

## Exclusions
- Observed candidates come only from validation/test idmap records. Excluded: any record whose source id, operator group,
  registrable domain or rendered message hash appears in the training idmap, the training risk rows (v4, v4-clean, v5-clean),
  replay_v2, development v1/v2 or evaluation v1/v2. One packet per operator group and domain.
- Controlled families use new names and values; two action_lure families reuse field mechanisms of the disclosed
  synthetic training families with different records.

## Overlap method
- Exact: sha256 of length-prefixed system+user text and of user text alone; zero matches required to freeze.
- Near-duplicate: token 5-gram Jaccard over the evidence-body projection (key=value fields, claim and excerpt words;
  header line, system prompt and template labels removed, because literal-body Jaccard exceeds 0.77 for every
  pair). Packets at or above 0.8 against any corpus above were dropped before freezing. Counts are in manifest.json.

## Metrics
- Five-vector macro-F1 from bench_contract.summarize_rows (positive/negative/unknown per vector), decision accuracy,
  unsafe-go count, benign false alerts (gold go predicted caution or no_go), citation precision and gold-support
  coverage. Report observed, controlled and all cohorts, plus the 20-packet core subset (core_subset in the manifest)
  if compute runs short. Seeds 42, 43 and 44; report the mean and each seed.

## Integrity
- manifest.json records the sha256 of packets.json, bench_contract.py, build_challenge.py and every source file.
- python3 build_challenge.py reproduces packets.json byte for byte.
