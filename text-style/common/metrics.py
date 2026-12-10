import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def metrics_from_predictions(y_true, y_pred, labels):
    """
    打分：准确率、Macro-F1、每个类别的 P/R/F1、混淆矩阵
    """
    labels = list(labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    per_label = {
        label: {
            'precision': float(report[label]['precision']),
            'recall': float(report[label]['recall']),
            'f1': float(report[label]['f1-score']),
            'support': int(report[label]['support']),
        }
        for label in labels
    }
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)),
        'per_label': per_label,
        'confusion_matrix': matrix.tolist(),
        'labels': labels,
    }


def metrics_from_probs(y_true, probs, labels):
    """
    概率矩阵按列取最大值得到预测标签，再打分
    """
    labels = list(labels)
    y_pred = [labels[index] for index in np.asarray(probs).argmax(axis=1)]
    return metrics_from_predictions(y_true, y_pred, labels)


def top_confusions(metrics, k=5):
    """
    混淆矩阵里非对角线最大的 k 个格子：(真实标签, 预测标签, 条数)
    """
    labels = metrics['labels']
    matrix = np.asarray(metrics['confusion_matrix'])
    pairs = [
        (labels[i], labels[j], int(matrix[i, j]))
        for i in range(len(labels))
        for j in range(len(labels))
        if i != j and matrix[i, j] > 0
    ]  # 混淆矩阵双重循环来找非对角线
    return sorted(pairs, key=lambda item: item[2], reverse=True)[:k]


def bootstrap_macro_f1(y_true, y_pred, labels, n_rounds=1000, seed=42):
    """
    有放回重抽样估计 Macro-F1 的 95% 区间，用来判断两个分数的差距是不是噪声
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)  # 独立的随机数
    scores = []
    for _ in range(n_rounds):
        index = rng.integers(0, len(y_true), len(y_true))  # 有放回抽样
        scores.append(f1_score(y_true[index], y_pred[index], labels=list(labels), average='macro', zero_division=0))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def print_metrics(metrics, heading='Validation'):
    print(f'\n{heading}')
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print('\nlabel       precision  recall     f1    support')
    for label, row in metrics['per_label'].items():
        print(
            f"{label:<10}  {row['precision']:.4f}     {row['recall']:.4f}    "
            f"{row['f1']:.4f}  {row['support']}"
        )
    labels = metrics['labels']
    header = ' '.join(f'{label:>8}' for label in labels)
    print('\nConfusion matrix. Rows are true labels, columns are predictions.')
    print(f"{'':<10}{header}")
    for label, row in zip(labels, metrics['confusion_matrix']):
        cells = ' '.join(f'{value:8d}' for value in row)
        print(f'{label:<10}{cells}')
    confusions = top_confusions(metrics, k=3)
    if confusions:
        print('\nMost frequent confusions (true -> predicted):')
        for true, pred, count in confusions:
            print(f'  {true} -> {pred}: {count}')
