import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.model_dir = self.base_dir / 'models'
        self.model_path = self.model_dir / 'linear.joblib'
        self.metrics_path = self.model_dir / 'linear_val_metrics.json'
        self.val_probs_path = self.model_dir / 'linear_val_probs.npy'
        self.seed = 42
        self.ngram_range = (2, 4)
        self.min_df = 2
        self.max_features = 50000
        self.C = 4.0
        self.cv_folds = 5
        self.suspect_threshold = 0.1  # 模型没见过样本，标注类别的概率低于这个值就放到错误文件里，因为低的夸张
        self.review_threshold = 0.2  # --all-splits 的人工复查表放宽一些，大约 5% 的样本
