"""Development-only checkpoint selection; never reads final benchmark outputs."""
import argparse
import importlib.util
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_contract as contract
from modal_benchmark import invoke, load_packets


def tuned_pool_config(config, step):
    return {**config, "checkpoint": config["checkpoint"].rsplit("-", 1)[0] + "-" + str(step),
            "merge_adapter": True}


def choose_candidate(reports, base_general_score, allowed_drop=.05):
    eligible = [r for r in reports if r['general']['n']
                and r['general']['correct'] / r['general']['n'] >= base_general_score - allowed_drop]
    if not eligible:
        raise ValueError('No checkpoint passes the predeclared general-capability gate')
    return max(eligible, key=lambda r: (r['task_metrics']['macro_f1'],
               r['task_metrics']['decision_accuracy'], r['task_metrics']['schema_valid_rate'],
               r['general']['correct'] / r['general']['n'], -r['step']))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def evaluate_checkpoint(step, config, packets, panel, rubric, score_one, output_dir):
    import modal
    config = tuned_pool_config(config, step)
    service = modal.Cls.from_name('babel1-live-model', 'ModelService')(
        model_id=config['model_id'], model_revision=config['model_revision'], checkpoint=config['checkpoint'],
        merge_adapter=True)
    path = output_dir / f'development-checkpoint-{step}.json'
    report = {'stage': 'development_only', 'step': step, 'checkpoint': config['checkpoint'],
              'serving_variant': 'peft_merged',
              'risk_rows': [], 'general_rows': [], 'complete': False}
    if path.exists():
        report = json.loads(path.read_text())
        if report['checkpoint'] != config['checkpoint'] or report.get('serving_variant') != 'peft_merged':
            raise ValueError('existing development checkpoint belongs to another model or serving variant')
    done_risk = {r['packet_id'] for r in report['risk_rows']}
    for packet in packets:
        if packet['id'] in done_risk:
            continue
        result = invoke(service, config, contract.packet_messages(packet), 'tuned', 42, 768)
        scored = contract.score_row(packet, result)
        scored['serving_variant'] = result.get('serving_variant', 'peft_merged')
        scored['parameter_counts'] = result.get('parameter_counts')
        report['risk_rows'].append(scored)
        save(path, report)
    done_general = {r['id'] for r in report['general_rows']}
    for item in panel:
        if item['id'] in done_general:
            continue
        result = invoke(service, config, item['messages'], 'tuned', 42, 256)
        row = {'id': item['id'], 'category': item['category'], 'text': result['raw_text'],
               'truncated': result['truncated'], 'output_tokens': result['output_tokens'],
               'serving_variant': result.get('serving_variant', 'peft_merged'),
               'parameter_counts': result.get('parameter_counts')}
        row['correct'] = bool(score_one(row, rubric[item['id']]))
        report['general_rows'].append(row)
        save(path, report)
    report['task_metrics'] = contract.summarize_rows(report['risk_rows'])
    report['general'] = {'correct': sum(r['correct'] for r in report['general_rows']),
                         'n': len(report['general_rows']), 'truncated': sum(r['truncated'] for r in report['general_rows'])}
    report['complete'] = True
    save(path, report)
    print(json.dumps({'checkpoint': step, 'macro_f1': report['task_metrics']['macro_f1'], 'general': report['general']}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--packets', default=str(HERE / 'development_v2/packets.json'))
    parser.add_argument('--comparison-packets', default=str(HERE / 'evaluation_v2/packets.json'))
    parser.add_argument('--runtime', default=str(HERE / 'runtime-candidate-v5.json'))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    development_path = Path(args.packets)
    raw = development_path.read_bytes()
    document, packets = load_packets(development_path)
    manifest_path = development_path.with_name('manifest.json')
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert hashlib.sha256(raw).hexdigest() == manifest['packets_sha256']
    output_dir.mkdir(parents=True, exist_ok=True)
    save(output_dir / 'selected-development-packets.json', document)
    save(output_dir / 'selection-inputs.json', {'development_packet_sha256': hashlib.sha256(raw).hexdigest(),
         'rows_used': len(packets), 'comparison_packet_sha256': hashlib.sha256(Path(args.comparison_packets).read_bytes()).hexdigest(),
         'scorer_sha256': hashlib.sha256((HERE / 'bench_contract.py').read_bytes()).hexdigest()})
    print(json.dumps({'development_rows_used': len(packets)}), flush=True)
    final_messages = {contract.message_sha256(p['messages']) for p in json.loads(Path(args.comparison_packets).read_text())['packets']}
    assert not final_messages.intersection(contract.message_sha256(p['messages']) for p in packets), 'development/final input overlap'
    project = HERE.parents[2]
    scorer_path = project / 'agentshield/halo-run/score_panel.py'
    spec = importlib.util.spec_from_file_location('original_panel_scorer', scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    panel_path = project / 'agentshield/halo-run/sft-data-babel/panels/dev.jsonl'
    panel = [json.loads(line) for line in panel_path.read_text().splitlines()]
    rubric = scorer.load_rubric('dev')
    assert len(panel) == len({row['id'] for row in panel}) == 100
    baseline_path = project / '.scratch/halo-recovery-20261209/base-general-dev-generations.jsonl'
    _, correct, total, _ = scorer.score(baseline_path, 'dev')
    base_score = correct / total
    config = json.loads(Path(args.runtime).read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(evaluate_checkpoint, step, config, packets, panel, rubric, scorer.one, output_dir)
                for step in (50, 100, 150, 200)]
        reports = [job.result() for job in jobs]
    selected = choose_candidate(reports, base_score)
    summary = {'stage': 'development_only', 'base_general': {'correct': correct, 'n': total},
               'selection_rule': 'Exclude checkpoints >5 percentage points below base on the full general development panel; rank remaining checkpoints by macro F1, decision accuracy, schema validity, general score, then earlier step.',
               'selected_step': selected['step'], 'selected_checkpoint': selected['checkpoint'],
               'candidates': [{k: r[k] for k in ('step', 'checkpoint', 'task_metrics', 'general')} for r in reports]}
    save(output_dir / 'checkpoint-selection.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
