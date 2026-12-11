"""Recover development scoring after omitted action-gold serialization.

Uses original policy/assistant targets only. Preserves all cached model replies,
all model-message hashes and all vector labels. Performs no GPU inference.
"""
import hashlib
import json
import shutil
from pathlib import Path

import bench_contract as contract
from modal_benchmark import load_packets
from select_checkpoints import choose_candidate, save

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parents[2] / '.scratch/halo-recovery-20261209'
OUT = SCRATCH / 'checkpoint-selection'
before_path = SCRATCH / 'development-before-gold-decision.json'
after_path = HERE / 'development/packets.json'
before = json.loads(before_path.read_text())
after = json.loads(after_path.read_text())
assert [p['messages'] for p in before['packets']] == [p['messages'] for p in after['packets']]
assert [p['gold']['vectors'] for p in before['packets']] == [p['gold']['vectors'] for p in after['packets']]
selection_inputs = json.loads((OUT / 'selection-inputs.json').read_text())
excluded = set(selection_inputs['excluded_shared_host_ids'])
packets = [p for p in after['packets'] if p['id'] not in excluded]
selected_path = OUT / 'selected-development-packets.json'
save(selected_path, {'schema': 'babel.packet-bench/1', 'purpose': 'development_only', 'packets': packets})
_, packets = load_packets(selected_path)
packet_by_id = {p['id']: p for p in packets}
assert len(packet_by_id) == len(packets) == 44
reports = []
for step in (50, 100, 150, 200):
    path = OUT / f'development-checkpoint-{step}.json'
    report = json.loads(path.read_text())
    assert len(report['risk_rows']) == len(packets)
    assert len(report['general_rows']) == len({r['id'] for r in report['general_rows']}) == 100
    backup = path.with_suffix('.before-action-gold-repair.json')
    if not backup.exists():
        shutil.copyfile(path, backup)
    rescored = []
    for row in report['risk_rows']:
        packet = packet_by_id[row['packet_id']]
        assert row['packet_sha256'] == contract.message_sha256(packet['messages'])
        assert all(row['correctness']['vectors'][v]['gold'] == packet['gold']['vectors'][v]['status'] for v in contract.VECTORS)
        result = {'raw_text': row['raw_text'], 'truncated': row['truncated'], **row['timing']}
        rescored.append(contract.score_row(packet, result))
    report['risk_rows'] = rescored
    report['task_metrics'] = contract.summarize_rows(rescored)
    report['general'] = {'correct': sum(r['correct'] for r in report['general_rows']), 'n': len(report['general_rows']),
                         'truncated': sum(r['truncated'] for r in report['general_rows'])}
    report['complete'] = True
    report['action_gold_repair'] = 'Original target decision retained by generator; no model input/vector-label changes, no regenerated predictions.'
    save(path, report)
    reports.append(report)
base = json.loads((HERE / 'results/20261209-training-v4.json').read_text())['general_development_baseline']
selected = choose_candidate(reports, base['correct'] / base['n'])
summary = {'stage': 'development_only', 'base_general': {'correct': base['correct'], 'n': base['n']},
           'selection_rule': 'At most 5 percentage points below the base general development score; rank task macro F1, decision accuracy, schema validity, general score, then earlier checkpoint.',
           'selected_step': selected['step'], 'selected_checkpoint': selected['checkpoint'],
           'packet_count': len(packets), 'general_count': 100,
           'gold_serialization_repair': {'before_sha256': hashlib.sha256(before_path.read_bytes()).hexdigest(),
               'after_sha256': hashlib.sha256(after_path.read_bytes()).hexdigest(),
               'model_inputs_unchanged': True, 'vector_gold_unchanged': True,
               'basis': 'decision from pre-existing provided assistant targets and unchanged evidence-only policy; no model outputs used to annotate'},
           'candidates': [{k: r[k] for k in ('step', 'checkpoint', 'task_metrics', 'general')} for r in reports]}
save(OUT / 'checkpoint-selection.json', summary)
save(HERE / 'results/checkpoint-selection.json', summary)
print(json.dumps({'selected_step': selected['step'], 'candidates': [{'step': r['step'], 'macro_f1': r['task_metrics']['macro_f1'],
      'decision_accuracy': r['task_metrics']['decision_accuracy'], 'schema_valid_rate': r['task_metrics']['schema_valid_rate'],
      'general': r['general']} for r in reports]}, indent=2))
