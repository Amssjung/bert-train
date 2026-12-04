import json
import sys
import tempfile
from pathlib import Path
import fasttext
import pandas as pd
from baseline_2.linear import load_split, print_metrics, metrics_from_predictions
from config import Config


def character_tokens(text):
    """
    :return: 分字，只要不是空格，就转成1 2 3 4 ...
    """
    return ' '.join(ch for ch in str(text) if not ch.isspace())


def write_labeled_file(frame, path):
    """
    改fasttext需要的格式
    """
    lines = []
    for text, label in zip(frame['text'], frame['label']):
        tokens = character_tokens(text)
        if not tokens:
            tokens = '空'
        lines.append(f'__label__{label} {tokens}\n')
    path.write_text(''.join(lines), encoding='utf-8')


def predict_labels(model, texts):
    """
    在main函数中调用，跟后面连起来看，这里先分字，然后给模型预测
    得到预测标签，然后换掉__label__，后面的概率不需要
    """
    prepared = [character_tokens(text) or '空' for text in texts]
    labels, _probs = model.predict(prepared)
    return [row[0].replace('__label__', '') for row in labels]


def train_model(train_file, conf, verbose: int = 2):
    """
    :return: 调用模型
    """
    return fasttext.train_supervised(
        input=str(train_file),
        lr=conf.fasttext_lr,
        dim=conf.fasttext_dim,
        epoch=conf.fasttext_epoch,
        wordNgrams=conf.fasttext_word_ngrams,
        minCount=conf.fasttext_min_count,  # 丢掉只在一条训练文本出现的片段
        loss="softmax",
        seed=conf.seed,
        thread=conf.fasttext_threads,  # 线程大小，一般用一个，结果稳定，容易复现
        verbose=verbose  # 训练时打印进度
    )


def main():
    conf = Config()
    train_path = conf.processed_dir / 'train.csv'
    val_path = conf.processed_dir / 'val.csv'
    if not train_path.exists() or not val_path.exists():
        print('Missing train.csv or val.csv. Run python prepare.py first.', file=sys.stderr)
        return 1
    train = load_split(train_path)
    val = load_split(val_path)
    with tempfile.TemporaryDirectory() as directory:
        labeled = Path(directory) / 'train.txt'
        write_labeled_file(train, labeled)  # 建立临时文件夹收到分好字的数据
        model = train_model(labeled, conf)  # 训练模型
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(conf.fasttext_model_path))
    prediction = predict_labels(model, val['text'])
    metrics = metrics_from_predictions(val['label'], prediction, conf.labels)
    conf.fasttext_metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=True, indent=2),
        encoding='utf-8'
    )  # 保存
    print_metrics(metrics, heading='Validation fastText')  # 打印
    if conf.baseline_metrics_path.exists():
        previous = json.loads(conf.baseline_metrics_path.read_text(encoding="utf-8"))
        print(f"\nLogistic regression Macro-F1: {previous['macro_f1']:.4f}")
        print(f"fastText Macro-F1:             {metrics['macro_f1']:.4f}")
    print(f"\nSaved model to {conf.fasttext_model_path}")
    print(f"Saved metrics to {conf.fasttext_metrics_path}")
    print("test.csv was not used.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
