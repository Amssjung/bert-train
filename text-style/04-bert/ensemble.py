import argparse
import sys

import numpy as np
import torch

from config import Config
from common.bert_runtime import RUNS_DIR, load_run, predict_proba, run_dir, run_labels, run_settings
from common.io import load_probs, load_split, require_splits, write_json
from common.linear import linear_proba, load_linear
from common.metrics import metrics_from_probs, print_metrics

ENSEMBLE_FILE = RUNS_DIR / 'ensemble.json'


def bert_probs(path, split, frame, conf):
    """
    train.py 存了 val_probs.npy，evaluate.py 存了 test_probs.npy，有就直接读，没有再算
    """
    cached = path / f'{split}_probs.npy'
    if cached.exists():
        return load_probs(cached)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, tokenizer = load_run(path, device)
    return predict_proba(model, tokenizer, frame['text'], run_settings(path), device, batch_size=conf.eval_batch_size)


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
    parser = argparse.ArgumentParser(description='Blend BERT and logistic regression probabilities')
    parser.add_argument('--run', default=None, help='run folder name under models/; default is models/best_run.txt')
    args = parser.parse_args()
    try:
        val_path, test_path = require_splits('val', 'test')
        path = run_dir(args.run)
        linear = load_linear()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    labels = run_labels(path)
    val, test = load_split(val_path), load_split(test_path)

    val_bert, val_linear = bert_probs(path, 'val', val, conf), linear_proba(linear, val['text'], labels)
    weight, val_f1, curve = search_weight(val['label'], val_bert, val_linear, labels)
    print('Weight search on val (w = BERT share):')
    for score, w in curve[::4]:
        print(f'  w={w:.2f}  val Macro-F1 {score:.4f}')
    print(f'Best w = {weight:.2f}, val Macro-F1 {val_f1:.4f}')

    test_bert, test_linear = bert_probs(path, 'test', test, conf), linear_proba(linear, test['text'], labels)
    results = {
        'bert': metrics_from_probs(test['label'], test_bert, labels),
        'linear': metrics_from_probs(test['label'], test_linear, labels),
        'ensemble': metrics_from_probs(test['label'], weight * test_bert + (1 - weight) * test_linear, labels),
    }
    print_metrics(results['ensemble'], heading=f'Test ensemble (w={weight:.2f})')
    print('\nTest Macro-F1:')
    for name, metrics in results.items():
        print(f"  {name:<9} {metrics['macro_f1']:.4f}")
    write_json(ENSEMBLE_FILE, {
        'run': path.name,
        'weight': weight,
        'val_macro_f1': val_f1,
        'test_macro_f1': {name: metrics['macro_f1'] for name, metrics in results.items()},
    })
    print(f'\nSaved {ENSEMBLE_FILE}. The 06-app "ensemble" backend uses this weight.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
