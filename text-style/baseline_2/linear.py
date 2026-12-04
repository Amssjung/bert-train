import json
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .config import Config


def load_split(path):
    """
    读数据，空值换成空字符串
    """
    frame = pd.read_csv(path)
    frame['text'] = frame['text'].astype('string').fillna('')
    frame['label'] = frame['label'].astype('string').fillna('')
    return frame


def build_model(conf):
    """
    组装转化词向量和基线模型
    :return: pip按顺序打包，前面名字，后面模型，有先后顺序，保证了先变向量后进模型
    """
    vectorizer = TfidfVectorizer(
        analyzer='char',  # 按字切
        ngram_range=conf.ngram_range,  # 取range中的字数片段
        min_df=conf.min_df,  # 片段至少在训练文本中只出现过min次
        max_features=conf.max_features,  # 片段太多只留重要的max个
        sublinear_tf=True  # 在一句出现的重复片段，次数要取对数再加1，以防认为其很重要
    )
    classifier = LogisticRegression(
        class_weight='balanced',  # 结合样本多少取权重，样本少，权重大，反之亦然
        solver='lbfgs',  # 权重算法,摸一下有介绍
        max_iter=2000,  # 最多更新2000轮
        random_state=conf.seed
    )
    return Pipeline([('tfidf', vectorizer), ('clf', classifier)])


def metrics_from_predictions(y_true, y_pred, labels):
    """
    打分
    :return:打分的内容
    """
    labels = list(labels)
    report = classification_report(
        y_true,  # 真实标签
        y_pred,  # 预测标签
        labels=labels,  # 告诉函数标签是哪几个，按顺序来
        output_dict=True,  # 结果是字典
        zero_division=0  # 预测的类别可以0，不报错
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    # 定义混淆矩阵
    per_label = {}
    for label in labels:
        row = report[label]
        per_label[label] = {
            'precision': float(row['precision']),
            'recall': float(row['recall']),
            'f1': float(row['f1-score']),
            'support': int(row['support'])
        }  # 字面意思，遍历标签，从报告中取值放到新的字典里
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'macro_f1': float(
            f1_score(
                y_true,
                y_pred,
                labels=labels,
                average='macro',
                zero_division=0,
            )
        ),
        'per_label': per_label,
        'confusion_matrix': matrix.tolist(),
        'labels': labels,
    }


def score(model, frame, labels):
    prediction = model.predict(frame["text"].astype(str))
    return metrics_from_predictions(frame["label"], prediction, labels)


def print_metrics(metrics, heading='Validation'):
    """
    打印，:<10,:.4f等操作只是让打印出来变得好看
    """
    print("\nValidation")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print("\nlabel       precision  recall     f1    support")
    for label, row in metrics["per_label"].items():
        print(
            f"{label:<10}  {row['precision']:.4f}     {row['recall']:.4f}    "
            f"{row['f1']:.4f}  {row['support']}"
        )
    labels = metrics["labels"]
    header = " ".join(f"{label:>8}" for label in labels)
    print("\nConfusion matrix. Rows are true labels, columns are predictions.")
    print(f"{'':<10}{header}")
    for label, row in zip(labels, metrics["confusion_matrix"]):
        cells = " ".join(f"{value:8d}" for value in row)
        print(f"{label:<10}{cells}")


def main():
    """
    凑流程
    """
    conf = Config()
    train_path = conf.processed_dir / 'train.csv'
    val_path = conf.processed_dir / 'val.csv'
    if not train_path.exists() or not val_path.exists():
        print('Missing train.csv or val.csv. Run python prepare.py first', file=sys.stderr)
        return 1
    train = load_split(train_path)
    val = load_split(val_path)
    model = build_model(conf)
    model.fit(train['text'].astype(str), train['label'].astype(str))
    metrics = score(model, val, conf.labels)
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, conf.baseline_model_path)
    conf.baseline_metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),  # 保存整个模型
        encoding='utf-8'
    )
    print_metrics(metrics)
    print(f'\nSaved model to {conf.baseline_model_path}')
    print(f'Saved metrics to {conf.baseline_metrics_path}')
    print('test.csv was not used')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
