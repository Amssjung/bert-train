import argparse
import statistics
from collections import defaultdict

from config import Config
from common.bert_runtime import BEST_RUN_FILE
from common.io import ROOT, read_json


def load_runs(runs_dir):
    """
    扫目录拼表
    """
    runs = []
    for metrics_path in sorted(runs_dir.glob('*/val_metrics.json')):
        # 匹配一层子目录
        folder = metrics_path.parent
        args = read_json(folder / 'train_args.json')
        test_path = folder / 'test_metrics.json'
        runs.append({
            'run': folder.name,
            'name': args['name'],
            'seed': args['seed'],
            'val': read_json(metrics_path)['macro_f1'],
            'test': read_json(test_path)['macro_f1'] if test_path.exists() else None,
        })
    return runs


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Compare runs by validation Macro-F1 and pick the best one')
    parser.add_argument('--no-write', action='store_true', help='do not update models/best_run.txt')
    args = parser.parse_args()

    print('Validation Macro-F1 of the baselines:')
    for title, path in (
        ('Logistic regression', ROOT / '02-baseline' / 'models' / 'linear_val_metrics.json'),
        ('fastText', ROOT / '03-fasttext' / 'models' / 'fasttext_val_metrics.json'),
    ):
        score = f"{read_json(path)['macro_f1']:.4f}" if path.exists() else 'not trained'
        print(f'  {title:<20} {score}')

    runs = load_runs(conf.runs_dir)
    if not runs:
        print('\nNo BERT runs yet. Train one with `python train.py` or `python experiments.py base`.')
        return 1
    groups = defaultdict(list)
    for run in runs:
        groups[run['name']].append(run)

    print('\nBERT experiments (selection uses val only; test is shown for reference):')
    print(f"  {'name':<10} {'seeds':>5}  {'val mean':>8}  {'val std':>7}  {'val min':>7}  {'test mean':>9}")
    summary = []
    for name, members in groups.items():
        vals = [run['val'] for run in members]
        tests = [run['test'] for run in members if run['test'] is not None]
        mean = statistics.mean(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        test_mean = f'{statistics.mean(tests):.4f}' if tests else '-'
        summary.append((mean, name))
        print(f'  {name:<10} {len(vals):>5}  {mean:>8.4f}  {std:>7.4f}  {min(vals):>7.4f}  {test_mean:>9}')

    print('\nAll runs:')
    for run in sorted(runs, key=lambda item: item['val'], reverse=True):
        test = f"{run['test']:.4f}" if run['test'] is not None else '-'
        print(f"  {run['run']:<20} val {run['val']:.4f}  test {test}")

    best_name = max(summary)[1]
    best_run = max(groups[best_name], key=lambda item: item['val'])['run']
    print(f'\nBest experiment by mean val Macro-F1: {best_name}; its best seed: {best_run}')
    if not args.no_write:
        BEST_RUN_FILE.write_text(best_run + '\n', encoding='utf-8')
        print(f'Wrote {BEST_RUN_FILE}. evaluate.py, ensemble.py, 05 and 06 use this run by default.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
