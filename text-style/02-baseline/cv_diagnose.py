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


def out_of_fold_probs(frame, labels, conf, style_features=False):
    """
    K 折交叉验证：每条样本的概率都来自没见过它的模型
    返回每折的 Macro-F1 和全体样本的 out-of-fold 概率
    """
    folds = StratifiedKFold(n_splits=conf.cv_folds, shuffle=True, random_state=conf.seed)
    probs = np.zeros((len(frame), len(labels)), dtype=np.float64)
    scores = []
    for fold, (train_index, holdout_index) in enumerate(folds.split(frame['text'], frame['label']), start=1):
        # 左三右三，一一对应，标签就是分层依据，从FOLD1开始打印
        train = frame.iloc[train_index]  # 按照得到的标签取训练样本
        holdout = frame.iloc[holdout_index]  # 按照得到的index折数预测
        model = build_model(conf, style_features=style_features)
        model.fit(train['text'], train['label'])
        fold_probs = linear_proba(model, holdout['text'], labels)
        probs[holdout_index] = fold_probs  # 得到的概率填回矩阵
        score = metrics_from_probs(holdout['label'], fold_probs, labels)['macro_f1']
        scores.append(score)
        print(f'Fold {fold}/{conf.cv_folds}: Macro-F1 {score:.4f}')
    return scores, probs


def suspected_label_errors(frame, probs, labels, threshold):
    """
    模型在没见过这条样本时，给它的标注标签的概率低于 threshold，这里定了是0.1，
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


def review_sheet(frame, suspects):
    """
    人工复查用的表：在 new_label 列填正确标签，填 drop 表示有歧义、删掉，留空表示原标签没问题
    存成 01-data/data/label_fixes.csv 后，prepare.py 会按它改标签
    """
    split_of = dict(zip(frame['text'], frame['split']))
    sheet = suspects[['text', 'label', 'predicted', 'prob_of_label']].copy()
    # 这里跟上面就是顺下来的
    sheet.insert(0, 'split', [split_of[text] for text in sheet['text']])
    sheet['new_label'] = ''
    return sheet


def main(argv=None):
    """
    这里用了前面的命令行参数
    """
    conf = Config()
    parser = argparse.ArgumentParser(description='Cross-validated LR: score spread and suspected label errors')
    parser.add_argument('--style', action='store_true', help='add the handcrafted style features')
    parser.add_argument('--all-splits', action='store_true',
                        help='also include test and write label_review.csv for a manual label audit; '
                             'the CV scores then cover test, so do not use them to pick models')
    args = parser.parse_args(argv)
    names = ('train', 'val', 'test') if args.all_splits else ('train', 'val')
    try:
        paths = require_splits(*names)  # 按名字查文件
        labels = read_labels()  # 按标签顺序读
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    # 下面就是拼表，打分，保存那一套，这里也是为了好看，写的很复杂
    frame = pd.concat([load_split(path).assign(split=name) for name, path in zip(names, paths)], ignore_index=True)
    scope = '+'.join(names)
    note = 'test is included for the label audit only' if args.all_splits else 'test.csv is not used'
    print(f'{conf.cv_folds}-fold CV on {scope} ({len(frame)} rows). {note}.\n')
    scores, probs = out_of_fold_probs(frame, labels, conf, style_features=args.style)
    metrics = metrics_from_probs(frame['label'], probs, labels)
    print(f'\nMacro-F1 across folds: mean {np.mean(scores):.4f}, std {np.std(scores):.4f}, '
          f'min {np.min(scores):.4f}, max {np.max(scores):.4f}')
    print_metrics(metrics, heading=f'Out-of-fold predictions ({scope})')
    threshold = conf.review_threshold if args.all_splits else conf.suspect_threshold
    suspects = suspected_label_errors(frame, probs, labels, threshold)
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    share = len(suspects) / max(1, len(frame))
    print(f'\nSuspected label errors (prob of given label < {threshold}): '
          f'{len(suspects)} rows ({share:.2%})')
    if len(suspects):
        print(suspects.head(15).to_string(index=False, max_colwidth=40))
    if args.all_splits:  # 这里是动了测试集
        sheet = review_sheet(frame, suspects)
        review_path = conf.model_dir / 'label_review.csv'
        sheet.to_csv(review_path, index=False, encoding='utf-8-sig')
        print('\nSuspects per split: ' + ', '.join(f'{name} {int((sheet["split"] == name).sum())}' for name in names))
        print(f'Saved {review_path}')
        print('Fill new_label (a label, or drop), save it as 01-data/data/label_fixes.csv and rerun prepare.py.')
        return 0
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
    print(f'\nSaved {suspects_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
