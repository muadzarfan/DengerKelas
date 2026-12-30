"""Compare completed validation evidence only; never opens the final test set."""
from pathlib import Path
from src.data.common import ROOT, digest, read_json, read_jsonl, write_json


def report(folder=ROOT/'results/step5'):
    folder = Path(folder)
    state = read_json(folder/'suite.json')
    results = {}
    for condition in ('B', 'E1', 'E2'):
        entry = state['conditions'].get(condition)
        if not entry or entry['status'] != 'completed':
            continue
        output = Path(entry['output'])
        if digest(output/'summary.json') != entry['summary_sha256']:
            raise ValueError('Completed run summary changed')
        summary = read_json(output/'summary.json')
        # Include evaluation history preceding an interruption/recovery.
        attempts = entry.get('prior_attempts', []) + [entry]
        evaluations = {}
        training = {}
        for attempt in attempts:
            events = Path(attempt['output'])/'events.jsonl'
            if not events.exists():
                continue
            for row in read_jsonl(events):
                if row['event'] == 'optimizer_step':
                    training[row['global_step']] = row
                elif row['event'] == 'evaluation' and row['scope'].startswith('validation_clean_step'):
                    evaluations[row['global_step']] = row
        if set(evaluations) != {159, 318, 477, 636} or set(training) != set(range(1, 637)):
            raise ValueError('Missing official optimizer/evaluation history')
        best_step = min(evaluations, key=lambda step: (evaluations[step]['wer'], step))
        if summary['progress']['best_validation_wer'] != evaluations[best_step]['wer']:
            raise ValueError('Checkpoint choice disagrees with clean validation WER')
        # Retrieve noisy metrics from the attempt that generated this checkpoint.
        best = evaluations[best_step]
        best_output = Path(best['prediction_file']).parent
        noise = {c: read_json(best_output/f'validation_{c}_step{best_step}_metrics.json') for c in ('15dB', '5dB')}
        if any(m['examples'] != 345 or m['split'] != 'validation' for m in [best, *noise.values()]):
            raise ValueError('Comparison requires the full eligible validation split')
        results[condition] = {'best_step': best_step, 'checkpoint': summary['progress']['best_checkpoint'],
                              'clean_wer': best['wer'], '15dB_wer': noise['15dB']['wer'], '5dB_wer': noise['5dB']['wer'],
                              'validation_examples': 345, 'total_optimizer_steps': 636,
                              'curve': [{'step': s, 'validation_wer': evaluations[s]['wer'],
                                         'validation_loss': evaluations[s]['loss']} for s in sorted(evaluations)],
                              'training_curve': [{'step': s, 'loss': training[s]['train_loss']} for s in sorted(training)]}
    complete = len(results) == 3
    # A project checkpoint recommendation is withheld until all comparisons finish.
    selected = min(results, key=lambda c: (results[c]['clean_wer'], ('B', 'E1', 'E2').index(c))) if complete else None
    result = {'status': 'completed' if complete else 'partial', 'conditions': results,
              'selected_condition': selected, 'selection': 'clean validation corpus WER; B/E1/E2 order breaks condition ties',
              'final_test_evaluated': False, 'application_model_changed': False,
              'scope': 'validation comparison only; no final generalization claim'}
    write_json(folder/'comparison.json', result)
    if results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for condition, row in results.items():
            curve = row['curve']; train = row['training_curve']
            axes[0].plot([r['step'] for r in train], [r['loss'] for r in train], alpha=.65, label=condition)
            axes[1].plot([r['step'] for r in curve], [r['validation_loss'] for r in curve], marker='o', label=condition)
            axes[2].plot([r['step'] for r in curve], [100*r['validation_wer'] for r in curve], marker='o', label=condition)
        for axis, title in zip(axes, ('Training token CE per update', 'Clean validation token CE', 'Clean validation generated WER (%)')):
            axis.set_title(title); axis.set_xlabel('Optimizer step'); axis.grid(alpha=.25); axis.legend()
        fig.suptitle('DengerKelas Step 5 — actual validation evidence' + ('' if complete else ' (partial)'))
        fig.tight_layout(); fig.savefig(folder/'learning_curves.png', dpi=160); plt.close(fig)
    lines = ['# Step 5 — actual validation comparison', '',
             f"Status: **{result['status']}**. Completed conditions: {len(results)}/3.", '',
             '| Condition | Best step | Clean WER | 15 dB WER | 5 dB WER |',
             '|---|---:|---:|---:|---:|']
    lines += [f"| {c} | {r['best_step']} | {r['clean_wer']:.2%} | {r['15dB_wer']:.2%} | {r['5dB_wer']:.2%} |" for c, r in results.items()]
    lines += ['', f"Selected condition: {selected or 'withheld until all conditions complete'}.", '',
              'Full eligible validation: 345 examples per condition. Selection uses clean validation WER only.',
              'No final-test inference, model deployment, human usability evidence or final-quality conclusion.']
    (folder/'COMPARISON.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    print(report())
