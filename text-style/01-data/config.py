import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.processed_dir = self.base_dir / 'data'
        self.data_path = str(self.processed_dir / 'zh.csv')
        self.class_path = str(self.processed_dir / 'class.txt')
        self.fixes_path = self.processed_dir / 'label_fixes.csv'  # 人工复查后的改标，可选
        self.seed = 42
        self.holdout_ratio = 0.2
        self.val_within_holdout = 0.5
