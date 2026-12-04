import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包


class Config:
    """
    默认值就是原来 bert.py 的设置，`python train.py --name base` 能复现原来的结果
    每一项改进都是一个开关，组合方式见 experiments.py
    """

    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.runs_dir = self.base_dir / 'models'
        # 本地文件夹或 Hugging Face 模型名，例如 hfl/chinese-macbert-large
        self.model_path = str(self.base_dir / 'chinese-macbert-base')
        self.max_length = 128
        self.truncation = 'head'  # head 或 head_tail
        self.head_ratio = 0.5  # head_tail 时开头占的比例
        self.epochs = 4
        self.patience = 1
        self.batch_size = 16
        self.eval_batch_size = 64
        self.lr = 2e-5
        self.weight_decay = 0.01
        self.warmup_ratio = 0.1
        self.max_grad_norm = 1.0
        self.class_weights = True
        self.label_smoothing = 0.0
        self.fgm_epsilon = 0.0  # 大于 0 时开启 FGM 对抗训练，常用 1.0
        self.amp = True  # 只在 GPU 上生效
        self.seed = 42
