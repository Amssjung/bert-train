from pathlib import Path


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.processed_dir = self.base_dir.parent / 'data_1' / 'data'
        self.labels = ('ecomm', 'news', 'tech', 'spoken')
        self.seed = 42
        self.model_dir = self.base_dir / 'models'
        self.baseline_metrics_path = self.processed_dir / 'baseline_val_metrics.json'
        self.fasttext_model_path = self.model_dir / 'baseline_fasttext.bin'
        self.fasttext_metrics_path = self.model_dir / 'fasttext_val_metrics.json'
        self.fasttext_dim = 100
        self.fasttext_lr = 0.3
        self.fasttext_epoch = 15
        self.fasttext_word_ngrams = 3
        self.fasttext_min_count = 2
        self.fasttext_threads = 1
