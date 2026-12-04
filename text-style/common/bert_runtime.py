from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from common.encoding import encode_texts
from common.io import ROOT, read_json

RUNS_DIR = ROOT / '04-bert' / 'models'
BEST_RUN_FILE = RUNS_DIR / 'best_run.txt'
WEIGHT_FILES = ('pytorch_model.bin', 'model.safetensors')


def _is_model_dir(folder):
    has_config = (folder / 'config.json').exists() and (folder / 'vocab.txt').exists()
    has_weights = any((folder / name).exists() for name in WEIGHT_FILES)
    return has_config and has_weights


def resolve_model_dir(path_or_name):
    """
    本地文件夹齐全就用它；文件夹里只套了一层子目录也能找到；
    本地不存在时原样返回，交给 from_pretrained 当 Hugging Face 模型名去下载
    """
    path = Path(path_or_name)
    if path.exists():
        if _is_model_dir(path):
            return str(path)
        matches = [item.parent for item in path.rglob('config.json') if _is_model_dir(item.parent)]
        if len(matches) == 1:
            return str(matches[0])
        raise FileNotFoundError(
            f'{path} exists but does not contain config.json, vocab.txt and '
            f'one of {WEIGHT_FILES} (found {len(matches)} candidate folders).'
        )
    return str(path_or_name)


def run_dir(name=None):
    """
    取一次训练的输出目录；不给名字就读 best_run.txt（summarize.py 写的）
    """
    if name is None:
        if not BEST_RUN_FILE.exists():
            raise FileNotFoundError(
                f'No run given and {BEST_RUN_FILE} is missing. '
                'Train a model and run `python summarize.py` in 04-bert, or pass --run.'
            )
        name = BEST_RUN_FILE.read_text(encoding='utf-8').strip()
    path = Path(name)
    if not path.is_absolute():
        path = RUNS_DIR / name
    if not (path / 'config.json').exists():
        raise FileNotFoundError(f'{path} is not a saved run. Train it with `python train.py` in 04-bert.')
    return path


def run_labels(model_or_path):
    """
    标签顺序以训练时写进 config.json 的 id2label 为准；可以传模型，也可以传 run 目录
    """
    if isinstance(model_or_path, (str, Path)):
        config = AutoConfig.from_pretrained(model_or_path)
    else:
        config = model_or_path.config
    id_to_label = {int(index): label for index, label in config.id2label.items()}
    return [id_to_label[index] for index in sorted(id_to_label)]


def run_settings(path):
    """
    训练时用的截断参数，预测时必须一致
    """
    args = read_json(Path(path) / 'train_args.json')
    return {
        'max_length': args['max_length'],
        'truncation': args['truncation'],
        'head_ratio': args['head_ratio'],
    }


def load_run(path, device):
    path = Path(path)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
    model.eval()
    return model, tokenizer


def quantize_dynamic(model):
    """
    动态量化：Linear 层权重存成 int8，推理时激活值动态量化，只能在 CPU 上跑
    """
    model = model.to('cpu').eval()
    return torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)


def load_quantized(path, quantized_path):
    """
    量化模型的 state_dict 要装进同样量化过的结构里，所以先建 fp32 模型再量化再加载
    """
    model, tokenizer = load_run(path, 'cpu')
    model = quantize_dynamic(model)
    model.load_state_dict(torch.load(quantized_path, map_location='cpu'))
    model.eval()
    return model, tokenizer


@torch.no_grad()
def predict_proba(model, tokenizer, texts, settings, device, batch_size=64):
    """
    批量预测，返回 (样本数, 类别数) 的概率矩阵
    """
    model.eval()
    outputs = []
    texts = list(texts)
    for start in range(0, len(texts), batch_size):
        encoded = encode_texts(tokenizer, texts[start:start + batch_size], **settings)
        encoded = {name: value.to(device) for name, value in encoded.items()}
        logits = model(**encoded).logits.float()
        outputs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not outputs:
        return np.zeros((0, model.config.num_labels), dtype=np.float32)
    return np.concatenate(outputs)
