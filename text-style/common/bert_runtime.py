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
    """
    看Bert里的东西有没有，WEIGHT_FILES里写了两个，我只导了一个，这个不影响
    :param folder:
    :return:
    """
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


def _is_ffn_output(name):
    """
    Bert里带attention的是前馈网络的线性变换和输出投影，看起来是线性层
    但是不是FFN，这里要FFN，FFN才是我们要的线性层，不是前面的功能性变换
    因为做量化只需要特定的层，这里对FFN层量化
    """
    return name.endswith('output.dense') and 'attention' not in name


# BERT 的 FFN 输出层（每层的 output.dense）激活值有少数极大的离群维度，
# 整个张量共用一个 int8 缩放系数时其余维度几乎都被量化成 0，所以这些层最容易掉点
QUANT_SCHEMES = {
    'all': ('per_tensor', lambda name: True),
    'per-channel': ('per_channel', lambda name: True),
    'keep-ffn-out': ('per_channel', lambda name: not _is_ffn_output(name)),
    'attention-only': ('per_channel', lambda name: 'attention' in name),
}
# 这块涉及这个Bert内部构造

def quantize_dynamic(model, scheme='keep-ffn-out'):
    """
    动态量化：选中的 Linear 层权重存成 int8，推理时激活值动态量化，只能在 CPU 上跑
    分类头始终保留 fp32，它只有几千个参数
    """
    from torch.ao.quantization import default_dynamic_qconfig, per_channel_dynamic_qconfig

    granularity, selected = QUANT_SCHEMES[scheme]
    qconfig = per_channel_dynamic_qconfig if granularity == 'per_channel' else default_dynamic_qconfig
    # 这里很抽象 前面解包完了后，四个方案只有per这个用per...另外三个用另一个，
    # 至于为什么 这里很难说明白
    model = model.to('cpu').eval()
    spec = {
        name: qconfig for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and not name.startswith('classifier') and selected(name)
    }
    return torch.ao.quantization.quantize_dynamic(model, spec, dtype=torch.qint8)


def load_quantized(path, quantized_path):
    """
    量化模型的 state_dict 要装进同样量化过的结构里，所以先建 fp32 模型、按保存时的方案量化，再加载
    方案记录在同名的 .json 里（quantize.py 写的）
    """
    quantized_path = Path(quantized_path)
    info = quantized_path.with_suffix('.json')  # with_suffix是换后缀
    scheme = read_json(info).get('scheme', 'all') if info.exists() else 'all'
    # 这里其实就是在调用的时候要确保你确实是做的量化对应你跑的方案结构，如果不匹配
    # 那么就会报错，结构不同量化的方案也不同，如果你是一步一步顺下来，其实不要这边也可以
    # baseline->fasttext或者别的或者不要->Bert->压缩（量化）
    # 这个流程每次都是一步走下来，那么不用这部分也可以
    model, tokenizer = load_run(path, 'cpu')
    model = quantize_dynamic(model, scheme)
    model.load_state_dict(torch.load(quantized_path, map_location='cpu'))
    model.eval()
    return model, tokenizer


@torch.no_grad()  # 跟with torch.no_grad()一样，这里装饰函数
def predict_proba(model, tokenizer, texts, settings, device, batch_size=64):
    """
    批量预测，返回 (样本数, 类别数) 的概率矩阵
    """
    model.eval()
    outputs = []
    texts = list(texts)
    for start in range(0, len(texts), batch_size):  # 后面都是调用函数，解包...
        encoded = encode_texts(tokenizer, texts[start:start + batch_size], **settings)
        encoded = {name: value.to(device) for name, value in encoded.items()}
        logits = model(**encoded).logits.float()
        outputs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not outputs:
        return np.zeros((0, model.config.num_labels), dtype=np.float32)
    return np.concatenate(outputs)
