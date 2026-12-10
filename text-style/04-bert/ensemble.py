import argparse
import re
import sys

import numpy as np
import torch

from config import Config
from common.bert_runtime import RUNS_DIR, load_run, predict_proba, run_dir, run_labels, run_settings
from common.io import load_probs, load_split, require_splits, write_json
from common.linear import linear_proba, load_linear
from common.metrics import bootstrap_macro_f1, metrics_from_probs, print_metrics

ENSEMBLE_FILE = RUNS_DIR / 'ensemble.json'


def bert_probs(path, split, frame, conf):
    """
    train.py 存了 val_probs.npy，
    evaluate.py 存了 test_probs.npy，有就直接读，没有再算
    其实就是提缓存
    """
    cached = path / f'{split}_probs.npy'
    if cached.exists():
        return load_probs(cached)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, tokenizer = load_run(path, device)
    return predict_proba(model, tokenizer, frame['text'], run_settings(path), device, batch_size=conf.eval_batch_size)


def group_runs(group):
    """
    同一组实验的所有种子：models/<group>-s42、<group>-s43 ...
    """
    pattern = re.compile(rf'{re.escape(group)}-s\d+')  #  正则
    runs = sorted(path for path in RUNS_DIR.iterdir() if pattern.fullmatch(path.name) and (path / 'config.json').exists())
    if not runs:
        raise FileNotFoundError(f'No runs named {group}-s<seed> under {RUNS_DIR}.')
    return runs


def search_weight(val_labels, bert, linear, labels, step=0.05):
    """
    p = w * BERT + (1 - w) * LR，在验证集上找 Macro-F1 最高的 w
    w = 1 就是只用 BERT，所以融合在验证集上不会比 BERT 单独差
    """
    results = []
    for weight in np.round(np.arange(0.0, 1.0 + 1e-9, step), 2):
        mixed = weight * bert + (1 - weight) * linear
        results.append((metrics_from_probs(val_labels, mixed, labels)['macro_f1'], float(weight)))
    best_f1, best_weight = max(results, key=lambda item: (item[0], item[1]))
    return best_weight, best_f1, results


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Average the seeds of one experiment, then blend with logistic regression')
    parser.add_argument('--run', default=None, help='single run under models/; default is models/best_run.txt')
    parser.add_argument('--group', default=None,
                        help='experiment whose seeds are averaged; default is the group of --run')
    args = parser.parse_args()
    try:
        val_path, test_path = require_splits('val', 'test')
        single = run_dir(args.run)
        group = args.group or re.sub(r'-s\d+$', '', single.name)
        runs = group_runs(group)
        linear = load_linear()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    labels = run_labels(single)
    for path in runs:
        if run_labels(path) != labels:
            print(f'{path.name} has a different label order from {single.name}', file=sys.stderr)
            return 1
    val, test = load_split(val_path), load_split(test_path)
    print(f"Averaging {len(runs)} runs of '{group}': {', '.join(path.name for path in runs)}")

    val_seeds = np.mean([bert_probs(path, 'val', val, conf) for path in runs], axis=0)
    val_linear = linear_proba(linear, val['text'], labels)
    weight, val_f1, curve = search_weight(val['label'], val_seeds, val_linear, labels)
    print('Weight search on val (w = share of the seed average):')
    for score, w in curve[::4]:
        print(f'  w={w:.2f}  val Macro-F1 {score:.4f}')
    print(f'Best w = {weight:.2f}, val Macro-F1 {val_f1:.4f}')

    test_single = bert_probs(single, 'test', test, conf)
    test_seeds = np.mean([bert_probs(path, 'test', test, conf) for path in runs], axis=0)
    test_linear = linear_proba(linear, test['text'], labels)
    test_mixed = weight * test_seeds + (1 - weight) * test_linear
    results = {
        f'bert {single.name}': metrics_from_probs(test['label'], test_single, labels),
        f'bert x{len(runs)} seeds': metrics_from_probs(test['label'], test_seeds, labels),
        'linear': metrics_from_probs(test['label'], test_linear, labels),
        'ensemble': metrics_from_probs(test['label'], test_mixed, labels),
    }
    print_metrics(results['ensemble'], heading=f'Test ensemble ({len(runs)} seeds, w={weight:.2f})')
    predicted = [labels[index] for index in test_mixed.argmax(axis=1)]
    low, high = bootstrap_macro_f1(test['label'], predicted, labels)
    print(f'\nMacro-F1 95% bootstrap interval of the ensemble: [{low:.4f}, {high:.4f}]')
    print('\nTest Macro-F1:')
    for name, metrics in results.items():
        print(f"  {name:<20} {metrics['macro_f1']:.4f}")
    write_json(ENSEMBLE_FILE, {
        'run': single.name,
        'runs': [path.name for path in runs],
        'weight': weight,
        'val_macro_f1': val_f1,
        'test_macro_f1': {name: metrics['macro_f1'] for name, metrics in results.items()},
    })
    print(f'\nSaved {ENSEMBLE_FILE}. The 06-app "ensemble" backend uses these runs and this weight.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
