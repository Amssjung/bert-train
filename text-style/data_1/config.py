from pathlib import Path


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.data_path = str(self.base_dir / 'data' / 'zh.csv')
        self.processed_dir = self.base_dir / 'data'
        self.class_path = str(self.base_dir / 'data' / 'class.txt')
        self.seed = 42
        self.holdout_ratio = 0.2
        self.val_within_holdout = 0.5
