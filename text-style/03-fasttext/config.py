import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.model_dir = self.base_dir / 'models'
        self.model_path = self.model_dir / 'fasttext.bin'
        self.metrics_path = self.model_dir / 'fasttext_val_metrics.json'
        self.seed = 42
        self.dim = 100
        self.lr = 0.3
        self.epoch = 15
        self.word_ngrams = 3
        self.min_count = 2
        self.threads = 1  # 一个线程结果稳定，容易复现
