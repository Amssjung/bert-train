"""
第二轮标签复查：用 BERT 做 K 折交叉验证，找第一轮（TF-IDF + LR）漏掉的错标

每条样本的概率都来自没见过它的那一折模型；模型判断和标注不一致、而且没在 label_fixes*.csv 里看过的行，
按“模型给标注标签的概率”从低到高写进 models/label_review_bert.csv
填好 new_label 后另存为 01-data/data/label_fixes_round2.csv，重跑 prepare.py
"""
import argparse
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import Config
from bert_classifier import build_model
from train import evaluate_probs, fine_tune
from utils import set_seed
from common.io import ROOT, load_split, read_labels, require_splits
from common.metrics import metrics_from_probs, print_metrics

FIXES_DIR = ROOT / '01-data' / 'data'


def parse_args(conf):
    parser = argparse.ArgumentParser(description='BERT cross-validation over train+val+test for a second label audit')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--max-length', type=int, default=conf.max_length)
    parser.add_argument('--model-path', default=conf.model_path)
    parser.add_argument('--limit', type=int, default=0, help='use only the first N rows (smoke tests)')
    args = parser.parse_args()
    conf.epochs = args.epochs
    conf.patience = args.epochs
    conf.max_length = args.max_length
    conf.model_path = args.model_path
    return args


def reviewed_texts():
    """
    前几轮复查表里出现过的文本都算看过，包括 new_label 留空（确认原标签没问题）的行
    """
    texts = set()
    for path in sorted(FIXES_DIR.glob('label_fixes*.csv')):
        try:
            sheet = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
        except UnicodeDecodeError:
            sheet = pd.read_csv(path, encoding='gbk', dtype=str)
        texts |= set(sheet['text'].fillna('').str.strip())  # 并集
    return texts


def out_of_fold_probs(frame, labels, conf, device, folds):
    """
    每折：从训练部分再分出 10% 做早停，在留出的那一折上预测
    """
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=conf.seed)
    probs = np.zeros((len(frame), len(labels)), dtype=np.float64)
    for fold, (train_index, holdout_index) in enumerate(splitter.split(frame['text'], frame['label']), start=1):
        part = frame.iloc[train_index]  # 这里也是左三右三，形式跟后面量化部分是一样的
        fit, early = train_test_split(part, test_size=0.1, stratify=part['label'], random_state=conf.seed)
        holdout = frame.iloc[holdout_index]
        set_seed(conf.seed)
        model, tokenizer, _ = build_model(conf, labels)
        print(f'\nFold {fold}/{folds}: train {len(fit)}, early stopping {len(early)}, holdout {len(holdout)}')
        fine_tune(model, tokenizer, fit, early, labels, conf, device)
        probs[holdout_index] = evaluate_probs(model, tokenizer, holdout, conf, device)
        score = metrics_from_probs(holdout['label'], probs[holdout_index], labels)['macro_f1']
        print(f'Fold {fold}/{folds}: holdout Macro-F1 {score:.4f}')
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    return probs


def main():
    conf = Config()
    args = parse_args(conf)
    names = ('train', 'val', 'test')
    try:
        paths = require_splits(*names)
        labels = read_labels()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    frame = pd.concat([load_split(path).assign(split=name) for name, path in zip(names, paths)], ignore_index=True)
    if args.limit:
        frame = frame.sample(n=min(args.limit, len(frame)), random_state=conf.seed).reset_index(drop=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'{args.folds}-fold BERT CV on train+val+test ({len(frame)} rows, labels after label_fixes*.csv) '
          f'on {device}. The scores cover test, so use them for the label audit only.')

    try:
        probs = out_of_fold_probs(frame, labels, conf, device, args.folds)
    except (OSError, FileNotFoundError) as error:
        print(f'Could not load {conf.model_path}: {error}', file=sys.stderr)
        return 1
    print_metrics(metrics_from_probs(frame['label'], probs, labels), heading='Out-of-fold predictions')

    label_index = {label: index for index, label in enumerate(labels)}
    table = frame[['split', 'text', 'label']].copy()
    table['predicted'] = [labels[index] for index in probs.argmax(axis=1)]
    table['prob_of_label'] = [probs[row, label_index[label]] for row, label in enumerate(frame['label'])]
    disagree = table[table['predicted'] != table['label']]
    seen = reviewed_texts()
    sheet = disagree[~disagree['text'].isin(seen)].sort_values('prob_of_label').reset_index(drop=True)
    sheet['new_label'] = ''

    conf.runs_dir.mkdir(parents=True, exist_ok=True)
    path = conf.runs_dir / 'label_review_bert.csv'
    sheet.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'\nBERT disagrees with {len(disagree)} labels; {len(disagree) - len(sheet)} of them were reviewed before.')
    print('New rows per split: ' + ', '.join(f'{name} {int((sheet["split"] == name).sum())}' for name in names))
    print(f'Saved {len(sheet)} rows to {path}')
    print('Fill new_label (a label, or drop; blank keeps the label), going from the top. '
          'Save it as 01-data/data/label_fixes_round2.csv and rerun prepare.py.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
