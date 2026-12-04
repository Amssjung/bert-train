from pathlib import Path


class Config:
    def __init__(self):
        self.bert_max_length = 128
        self.bert_epochs = 4
        self.bert_patience = 1
        self.bert_batch_size = 16
        self.bert_lr = 2e-5
        self.bert_weight_decay = 0.01
        self.seed = 42
        self.labels = ('ecomm', 'news', 'tech', 'spoken')
        self.base_dir = Path(__file__).resolve().parent
        self.processed_dir = self.base_dir.parent / 'data_1' / 'data'
        self.bert_model_path = self.base_dir / "chinese-macbert-base"
        self.bert_output_path = self.base_dir / 'models' / "macbert_style"
        self.bert_metrics_path = self.base_dir / 'models' / "macbert_val_metrics.json"
        self.baseline_metrics_path = self.base_dir.parent / 'data_1' / 'baseline_val_metrics.json'
        self.fasttext_metrics_path = self.base_dir.parent / 'fasttext_3' / 'fasttext_val_metrics.json'
