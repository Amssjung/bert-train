import argparse
import sys

import pandas as pd
import torch

from config import Config
from common.bert_runtime import load_run, predict_proba, run_dir, run_labels, run_settings
from common.io import load_split, require_splits, save_probs, write_json
from common.metrics import bootstrap_macro_f1, metrics_from_probs, print_metrics


def error_table(frame, probs, labels):
    """
    判错的样本，按模型的把握从高到低排：把握很高还判错的，最可能是标签有问题
    """
    predicted = [labels[index] for index in probs.argmax(axis=1)]
    label_index = {label: index for index, label in enumerate(labels)}
    table = pd.DataFrame({
        'text': frame['text'],
        'label': frame['label'],
        'predicted': predicted,
        'confidence': probs.max(axis=1),
        'prob_of_label': [probs[row, label_index[label]] for row, label in enumerate(frame['label'])],
    })
    wrong = table[table['label'] != table['predicted']]
    return wrong.sort_values('confidence', ascending=False).reset_index(drop=True)


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Score a saved run on the test (or val) split')
    parser.add_argument('--run', default=None, help='run folder name under models/; default is models/best_run.txt')
    parser.add_argument('--split', choices=('test', 'val', 'test_original'), default='test',
                        help='test_original is the test split before label_fixes.csv, written by prepare.py')
    args = parser.parse_args()
    try:
        (split_path,) = require_splits(args.split)
        path = run_dir(args.run)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, tokenizer = load_run(path, device)
    labels = run_labels(model)
    frame = load_split(split_path)
    probs = predict_proba(model, tokenizer, frame['text'], run_settings(path), device, batch_size=conf.eval_batch_size)
    metrics = metrics_from_probs(frame['label'], probs, labels)
    predicted = [labels[index] for index in probs.argmax(axis=1)]
    low, high = bootstrap_macro_f1(frame['label'], predicted, labels)
    metrics['macro_f1_95ci'] = [low, high]
    write_json(path / f'{args.split}_metrics.json', metrics)
    save_probs(path / f'{args.split}_probs.npy', probs)
    errors = error_table(frame, probs, labels)
    errors.to_csv(path / f'{args.split}_errors.csv', index=False, encoding='utf-8-sig')
    print_metrics(metrics, heading=f'{args.split.capitalize()} {path.name}')
    print(f'\nMacro-F1 95% bootstrap interval: [{low:.4f}, {high:.4f}] ({len(frame)} rows)')
    print('Two runs whose scores both fall inside this interval are not reliably different on this split.')
    print(f'\n{len(errors)} misclassified rows, most confident first:')
    if len(errors):
        print(errors.head(10).to_string(index=False, max_colwidth=40))
    print(f'\nSaved metrics, probabilities and {args.split}_errors.csv to {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
