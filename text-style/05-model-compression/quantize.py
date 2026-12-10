import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch

from config import Config
from common.bert_runtime import QUANT_SCHEMES, load_run, predict_proba, quantize_dynamic, run_dir, run_labels, run_settings
from common.io import load_split, require_splits, write_json
from common.metrics import metrics_from_probs


def state_size_mb(model):
    """
    跟之前做的类似，建立临时的文件来测大小
    """
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'model.pt'
        torch.save(model.state_dict(), path)
        return path.stat().st_size / 1024 / 1024


def latency_ms(predict, texts, warmup=5):
    """
    单条文本、batch=1 的 CPU 延迟中位数，接近线上一次请求的耗时
    """
    for text in texts[:warmup]:
        predict([text])  # 前面普遍跑得慢，不计入真时间
    timings = []
    for text in texts:
        start = time.perf_counter()
        predict([text])  # 真计时
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)


def quantized_path(conf, run_name):
    """
    量化模型路径
    """
    return conf.model_dir / f'{run_name}-int8.pt'


def main():
    """
    同样的命令行操作
    """
    conf = Config()
    parser = argparse.ArgumentParser(description='Dynamic int8 quantization of a saved BERT run (CPU inference)')
    parser.add_argument('--run', default=None, help='run folder under 04-bert/models; default is best_run.txt')
    parser.add_argument('--schemes', nargs='+', choices=sorted(QUANT_SCHEMES), default=list(QUANT_SCHEMES),
                        help='quantization schemes to compare on val')
    parser.add_argument('--tolerance', type=float, default=0.005,
                        help='keep the fastest scheme whose val Macro-F1 drop is at most this; '
                             'if none qualifies, keep the most accurate one')
    args = parser.parse_args()
    try:  # 取验证集，截断前样本，只用来做延迟测试
        (val_path,) = require_splits('val')
        path = run_dir(args.run)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    val = load_split(val_path)
    labels = run_labels(path)
    settings = run_settings(path)
    sample = list(val['text'])[:conf.latency_samples]

    def measure(model):
        """
        测量模型的 F1、延迟和大小
        """
        predict = lambda texts: predict_proba(model, tokenizer, texts, settings, 'cpu')
        f1 = metrics_from_probs(val['label'], predict(val['text']), labels)['macro_f1']
        return f1, latency_ms(predict, sample), state_size_mb(model)
    # 下面是同样的测量作用于不同的量化模型
    model, tokenizer = load_run(path, 'cpu')
    fp32_f1, fp32_ms, fp32_mb = measure(model)
    print(f'Run {path.name} on CPU, val rows {len(val)}, latency over {len(sample)} single-text requests')
    print(f"  {'scheme':<16} {'Macro-F1':>8} {'drop':>7} {'size MB':>8} {'CPU ms':>7}")
    print(f"  {'fp32':<16} {fp32_f1:>8.4f} {0:>7.4f} {fp32_mb:>8.1f} {fp32_ms:>7.1f}")
    rows, models = [], {}
    for scheme in args.schemes:
        model, tokenizer = load_run(path, 'cpu')
        quantized = quantize_dynamic(model, scheme)
        f1, ms, mb = measure(quantized)
        rows.append({'scheme': scheme, 'val_macro_f1': f1, 'f1_drop': fp32_f1 - f1, 'size_mb': mb, 'cpu_latency_ms': ms})
        models[scheme] = quantized
        print(f'  {scheme:<16} {f1:>8.4f} {fp32_f1 - f1:>7.4f} {mb:>8.1f} {ms:>7.1f}')

    acceptable = [row for row in rows if row['f1_drop'] <= args.tolerance]
    if acceptable:  # 在容忍度以内的找最快的，如果一个都没有，则在所有方案中找最准确的
        pick = min(acceptable, key=lambda row: row['cpu_latency_ms'])
        reason = f'fastest scheme within {args.tolerance} val Macro-F1 of fp32'
    else:
        pick = max(rows, key=lambda row: row['val_macro_f1'])
        reason = f'no scheme is within {args.tolerance} of fp32, so the most accurate one'
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    output = quantized_path(conf, path.name)  # 保存
    torch.save(models[pick['scheme']].state_dict(), output)
    write_json(output.with_suffix('.json'), {
        'run': path.name, 'scheme': pick['scheme'], 'fp32_mb': fp32_mb, 'fp32_val_macro_f1': fp32_f1,
        'fp32_cpu_latency_ms': fp32_ms, 'schemes': rows,
    })
    print(f"\nKept '{pick['scheme']}' ({reason}).")
    print(f'Saved {output}. Compare on test with `python benchmark.py`.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
