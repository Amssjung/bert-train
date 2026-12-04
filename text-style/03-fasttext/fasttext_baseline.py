import sys
import tempfile
from pathlib import Path

import fasttext

from config import Config
from common.io import load_split, read_labels, require_splits, write_json
from common.metrics import metrics_from_predictions, print_metrics


def character_tokens(text):
    """
    :return: 分字，只要不是空格，就用空格隔开，fastText 按空格切词
    """
    return ' '.join(ch for ch in str(text) if not ch.isspace())


def write_labeled_file(frame, path):
    """
    改fasttext需要的格式：__label__标签 字 字 字
    """
    lines = []
    for text, label in zip(frame['text'], frame['label']):
        tokens = character_tokens(text) or '空'
        lines.append(f'__label__{label} {tokens}\n')
    path.write_text(''.join(lines), encoding='utf-8')


def predict_labels(model, texts):
    """
    先分字，然后给模型预测，得到预测标签，然后换掉__label__
    直接调底层的 model.f.predict：fasttext 0.9.x 的 model.predict 在 NumPy 2 下会报 copy=False 的错
    """
    predictions = []
    for text in texts:
        (_prob, label), = model.f.predict(character_tokens(text) or '空', 1, 0.0, 'strict')
        predictions.append(label.replace('__label__', ''))
    return predictions


def train_model(train_file, conf, verbose=2):
    return fasttext.train_supervised(
        input=str(train_file),
        lr=conf.lr,
        dim=conf.dim,
        epoch=conf.epoch,
        wordNgrams=conf.word_ngrams,
        minCount=conf.min_count,
        loss='softmax',
        seed=conf.seed,
        thread=conf.threads,
        verbose=verbose
    )


def main():
    conf = Config()
    try:
        train_path, val_path = require_splits('train', 'val')
        labels = read_labels()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    train = load_split(train_path)
    val = load_split(val_path)
    with tempfile.TemporaryDirectory() as directory:
        labeled = Path(directory) / 'train.txt'
        write_labeled_file(train, labeled)
        model = train_model(labeled, conf)
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(conf.model_path))
    prediction = predict_labels(model, val['text'])
    metrics = metrics_from_predictions(val['label'], prediction, labels)
    write_json(conf.metrics_path, metrics)
    print_metrics(metrics, heading='Validation fastText')
    print(f'\nSaved model to {conf.model_path}')
    print(f'Saved metrics to {conf.metrics_path}')
    print('test.csv was not used.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
