import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 让本目录的脚本能 import 上一级的 common 包


class Config:
    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.model_dir = self.base_dir / 'models'
        self.benchmark_path = self.model_dir / 'benchmark.json'
        self.seed = 42
        # 蒸馏
        self.temperature = 2.0
        self.alpha = 0.7  # 软标签损失的权重，剩下的给真实标签的交叉熵
        self.hidden_size = 256
        self.num_layers = 2
        self.dropout = 0.3
        self.init_from_teacher = True  # 学生的词向量用老师的词向量初始化
        self.epochs = 15
        self.patience = 3
        self.batch_size = 64
        self.lr = 1e-3  # LSTM 从头训练，老师案例里的 5e-5 太小
        self.eval_batch_size = 128
        # 基准测试
        self.latency_samples = 100
