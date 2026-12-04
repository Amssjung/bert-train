import argparse
import sys
import tempfile
from pathlib import Path

import torch

from config import Config
from common.bert_runtime import load_run, predict_proba, quantize_dynamic, run_dir, run_labels, run_settings
from common.io import load_split, require_splits, write_json
from common.metrics import metrics_from_probs


def state_size_mb(model):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'model.pt'
        torch.save(model.state_dict(), path)
        return path.stat().st_size / 1024 / 1024


def quantized_path(conf, run_name):
    return conf.model_dir / f'{run_name}-int8.pt'


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Dynamic int8 quantization of a saved BERT run (CPU inference)')
    parser.add_argument('--run', default=None, help='run folder under 04-bert/models; default is best_run.txt')
    args = parser.parse_args()
    try:
        (val_path,) = require_splits('val')
        path = run_dir(args.run)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    val = load_split(val_path)
    labels = run_labels(path)
    settings = run_settings(path)
    model, tokenizer = load_run(path, 'cpu')
    fp32_size = state_size_mb(model)
    fp32 = metrics_from_probs(val['label'], predict_proba(model, tokenizer, val['text'], settings, 'cpu'), labels)
    quantized = quantize_dynamic(model)
    int8_size = state_size_mb(quantized)
    int8 = metrics_from_probs(val['label'], predict_proba(quantized, tokenizer, val['text'], settings, 'cpu'), labels)
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    output = quantized_path(conf, path.name)
    torch.save(quantized.state_dict(), output)
    write_json(conf.model_dir / f'{path.name}-int8.json', {
        'run': path.name, 'fp32_mb': fp32_size, 'int8_mb': int8_size,
        'fp32_val_macro_f1': fp32['macro_f1'], 'int8_val_macro_f1': int8['macro_f1'],
    })
    print(f'Run {path.name} on CPU')
    print(f"  fp32: {fp32_size:7.1f} MB, val Macro-F1 {fp32['macro_f1']:.4f}")
    print(f"  int8: {int8_size:7.1f} MB, val Macro-F1 {int8['macro_f1']:.4f}")
    print(f'\nSaved {output}. Compare latency with `python benchmark.py`.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
