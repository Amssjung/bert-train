import joblib
import numpy as np

from common.io import ROOT

LINEAR_MODEL_PATH = ROOT / '02-baseline' / 'models' / 'linear.joblib'


def load_linear(path=LINEAR_MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run `python linear.py` in 02-baseline first.')
    return joblib.load(path)


def linear_proba(model, texts, labels):
    """
    LR 的 predict_proba 按 model.classes_（字母序）排列，这里重排成 labels 的顺序，
    这样才能和 BERT 的概率按列相加
    """
    probs = model.predict_proba([str(text) for text in texts])
    order = [list(model.classes_).index(label) for label in labels]
    return np.asarray(probs)[:, order]
