import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # 爸爸的爸爸 text-style
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包
# 插在第一个，就算有同名，也会导这个

class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.processed_dir = self.base_dir / 'data'
        self.data_path = str(self.processed_dir / 'zh.csv')
        self.class_path = str(self.processed_dir / 'class.txt')
        self.seed = 42
        self.holdout_ratio = 0.2
        self.val_within_holdout = 0.5

    def fixes_paths(self):
        """
        人工复查后的改标，可选：label_fixes.csv 是第一轮，label_fixes_round2.csv 等按文件名顺序在后面
        """
        return sorted(self.processed_dir.glob('label_fixes*.csv'))  # sorted排序
