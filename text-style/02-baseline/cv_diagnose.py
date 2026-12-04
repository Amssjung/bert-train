import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import Config
from linear import build_model
from common.io import load_split, read_labels, require_splits, write_json
from common.linear import linear_proba
from common.metrics import metrics_from_probs, print_metrics, top_confusions


def out_of_fold_probs(frame, labels, conf, style_features):
    """
    K 折交叉验证：每条样本的概率都来自没见过它的模型
    返回每折的 Macro-F1 和全体样本的 out-of-fold 概率
    """
    folds = StratifiedKFold(n_splits=conf.cv_folds, shuffle=True, random_state=conf.seed)
    probs = np.zeros((len(frame), len(labels)), dtype=np.float64)
    scores = []
    for fold, (train_index, holdout_index) in enumerate(folds.split(frame['text'], frame['label']), start=1):
        train = frame.iloc[train_index]
        holdout = frame.iloc[holdout_index]
        model = build_model(conf, style_features=style_features)
        model.fit(train['text'], train['label'])
        fold_probs = linear_proba(model, holdout['text'], labels)
        probs[holdout_index] = fold_probs
        score = metrics_from_probs(holdout['label'], fold_probs, labels)['macro_f1']
        scores.append(score)
        print(f'Fold {fold}/{conf.cv_folds}: Macro-F1 {score:.4f}')
    return scores, probs


def suspected_label_errors(frame, probs, labels, threshold):
    """
    模型在没见过这条样本时，给它的标注标签的概率低于 threshold，
    并且另一个类别的概率很高——这些样本优先人工复查，可能是标错或本身有歧义
    """
    label_index = {label: index for index, label in enumerate(labels)}
    given = np.array([probs[row, label_index[label]] for row, label in enumerate(frame['label'])])
    predicted = [labels[index] for index in probs.argmax(axis=1)]
    table = pd.DataFrame({
        'text': frame['text'],
        'label': frame['label'],
        'predicted': predicted,
        'prob_of_label': given,
        'prob_of_predicted': probs.max(axis=1),
    })
    suspects = table[table['prob_of_label'] < threshold]
    return suspects.sort_values('prob_of_label').reset_index(drop=True)


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Cross-validated LR on train+val: score spread and suspected label errors')
    parser.add_argument('--no-style', action='store_true')
    args = parser.parse_args()
    try:
        train_path, val_path = require_splits('train', 'val')
        labels = read_labels()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    frame = pd.concat([load_split(train_path), load_split(val_path)], ignore_index=True)
    print(f'{conf.cv_folds}-fold CV on train+val ({len(frame)} rows). test.csv is not used.\n')
    scores, probs = out_of_fold_probs(frame, labels, conf, style_features=not args.no_style)
    metrics = metrics_from_probs(frame['label'], probs, labels)
    print(f'\nMacro-F1 across folds: mean {np.mean(scores):.4f}, std {np.std(scores):.4f}, '
          f'min {np.min(scores):.4f}, max {np.max(scores):.4f}')
    print_metrics(metrics, heading='Out-of-fold predictions (train+val)')
    suspects = suspected_label_errors(frame, probs, labels, conf.suspect_threshold)
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    suspects_path = conf.model_dir / 'suspected_label_errors.csv'
    suspects.to_csv(suspects_path, index=False, encoding='utf-8-sig')
    write_json(conf.model_dir / 'cv_summary.json', {
        'fold_macro_f1': scores,
        'mean': float(np.mean(scores)),
        'std': float(np.std(scores)),
        'out_of_fold': metrics,
        'top_confusions': top_confusions(metrics, k=10),
        'suspected_label_errors': int(len(suspects)),
    })
    share = len(suspects) / max(1, len(frame))
    print(f'\nSuspected label errors (prob of given label < {conf.suspect_threshold}): '
          f'{len(suspects)} rows ({share:.2%})')
    if len(suspects):
        print(suspects.head(15).to_string(index=False, max_colwidth=40))
    print(f'\nSaved {suspects_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
