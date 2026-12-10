import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / '01-data' / 'data'
CLASS_PATH = DATA_DIR / 'class.txt'


def read_labels(path=CLASS_PATH):
    """
    读类别文件，一行一个标签，文件里的顺序就是标签编号的顺序
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Put class.txt (one label per line) there.')
    labels = [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return tuple(labels)


def load_split(path):
    """
    读 prepare.py 切好的 train/val/test，空值换成空字符串
    """
    frame = pd.read_csv(path)
    frame['text'] = frame['text'].astype('string').fillna('').astype(str)
    frame['label'] = frame['label'].astype('string').fillna('').astype(str)
    return frame


def require_splits(*names):
    """
    检查 prepare.py 的输出是否存在，返回对应路径
    """
    paths = [DATA_DIR / f'{name}.csv' for name in names]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            'Missing ' + ', '.join(missing) + '. Run `python prepare.py` in 01-data first.'
        )
    return paths


def write_json(path, payload):
    """
    这里和下面就是转换json，保存概率
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_probs(path, probs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(probs, dtype=np.float32))


def load_probs(path):
    return np.load(path)
