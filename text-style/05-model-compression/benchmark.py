import argparse
import statistics
import sys
import time

import torch

from config import Config
from quantize import quantized_path
from common.bert_runtime import (
    WEIGHT_FILES, load_quantized, load_run, predict_proba, run_dir, run_labels, run_settings,
)
from common.bilstm import load_student, student_proba
from common.io import load_split, require_splits, write_json
from common.metrics import metrics_from_probs


def latency_ms(predict, texts, warmup=5):
    """
    单条文本、batch=1 的 CPU 延迟中位数，接近线上一次请求的耗时
    """
    for text in texts[:warmup]:
        predict([text])
    timings = []
    for text in texts:
        start = time.perf_counter()
        predict([text])
        timings.append((time.perf_counter() - start) * 1000)
    return statistics.median(timings)


def file_mb(*paths):
    return sum(path.stat().st_size for path in paths if path.exists()) / 1024 / 1024


def candidates(conf, path):
    """
    能找到的模型都比：fp32 BERT、int8 BERT、各种模式的 BiLSTM 学生
    """
    settings = run_settings(path)
    found = []
    model, tokenizer = load_run(path, 'cpu')
    found.append(('bert-fp32', file_mb(*(path / name for name in WEIGHT_FILES)),
                  lambda texts, m=model, t=tokenizer: predict_proba(m, t, texts, settings, 'cpu')))
    qpath = quantized_path(conf, path.name)
    if qpath.exists():
        qmodel, qtokenizer = load_quantized(path, qpath)
        found.append(('bert-int8', file_mb(qpath),
                      lambda texts, m=qmodel, t=qtokenizer: predict_proba(m, t, texts, settings, 'cpu')))
    for folder in sorted(conf.model_dir.glob('bilstm-*')):
        if not (folder / 'student.pt').exists():
            continue
        student, stokenizer, spec = load_student(folder, 'cpu')
        found.append((folder.name, file_mb(folder / 'student.pt'),
                      lambda texts, m=student, t=stokenizer, s=spec: student_proba(m, t, texts, s, 'cpu')))
    return found


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Test Macro-F1, size and CPU latency of the full and compressed models')
    parser.add_argument('--run', default=None, help='teacher run under 04-bert/models; default is best_run.txt')
    parser.add_argument('--tolerance', type=float, default=0.005,
                        help='a compressed model is recommended only if its Macro-F1 drop is at most this '
                             'and it is more than 1.2x faster on CPU')
    args = parser.parse_args()
    try:
        (test_path,) = require_splits('test')
        path = run_dir(args.run)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    torch.manual_seed(conf.seed)
    test = load_split(test_path)
    labels = run_labels(path)
    texts = list(test['text'])
    sample = texts[:conf.latency_samples]
    rows = []
    for name, size, predict in candidates(conf, path):
        probs = predict(texts)
        f1 = metrics_from_probs(test['label'], probs, labels)['macro_f1']
        rows.append({'model': name, 'test_macro_f1': f1, 'size_mb': size, 'cpu_latency_ms': latency_ms(predict, sample)})
        print(f'  measured {name}')
    reference = rows[0]
    print(f"\nTeacher run {path.name}, test rows {len(test)}, latency over {len(sample)} single-text requests on CPU")
    print(f"  {'model':<14} {'Macro-F1':>8} {'drop':>7} {'size MB':>8} {'CPU ms':>7} {'speedup':>7}")
    for row in rows:
        row['f1_drop'] = reference['test_macro_f1'] - row['test_macro_f1']
        row['speedup'] = reference['cpu_latency_ms'] / row['cpu_latency_ms']
        print(f"  {row['model']:<14} {row['test_macro_f1']:>8.4f} {row['f1_drop']:>7.4f} {row['size_mb']:>8.1f} "
              f"{row['cpu_latency_ms']:>7.1f} {row['speedup']:>6.1f}x")
    acceptable = [row for row in rows[1:] if row['f1_drop'] <= args.tolerance and row['speedup'] > 1.2]
    if acceptable:
        pick = min(acceptable, key=lambda row: row['cpu_latency_ms'])
        verdict = (f"{pick['model']} loses {pick['f1_drop']:.4f} Macro-F1 (tolerance {args.tolerance:.3f}), "
                   f"is {pick['speedup']:.1f}x faster on CPU and {pick['size_mb']:.0f} MB on disk: "
                   'worth using for CPU deployment.')
    else:
        verdict = (f'No compressed model is both within {args.tolerance:.3f} Macro-F1 of bert-fp32 and '
                   'more than 1.2x faster on CPU; keep the full model.')
    print('\n' + verdict)
    write_json(conf.benchmark_path, {'run': path.name, 'tolerance': args.tolerance, 'rows': rows, 'verdict': verdict})
    print(f'Saved {conf.benchmark_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
