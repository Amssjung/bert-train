import argparse
import sys

import torch

from config import Config
from quantize import latency_ms, quantized_path
from common.bert_runtime import (
    WEIGHT_FILES, load_quantized, load_run, predict_proba, run_dir, run_labels, run_settings,
)
from common.bilstm import load_student, student_proba
from common.io import load_split, read_json, require_splits, write_json
from common.metrics import metrics_from_probs


def file_mb(*paths):
    """
    加权重字节
    """
    return sum(path.stat().st_size for path in paths if path.exists()) / 1024 / 1024


def candidates(conf, path, extra_runs=()):
    """
    能找到的模型都比：fp32 BERT、int8 BERT、各种模式的 BiLSTM 学生，以及 --extra-runs 指定的小模型
    """
    settings = run_settings(path)
    found = []
    model, tokenizer = load_run(path, 'cpu')
    found.append(('bert-fp32', file_mb(*(path / name for name in WEIGHT_FILES)),
                  lambda texts, m=model, t=tokenizer: predict_proba(m, t, texts, settings, 'cpu')))
    qpath = quantized_path(conf, path.name)
    if qpath.exists():  # 这里和下面是能找到的模型都添进来
        qmodel, qtokenizer = load_quantized(path, qpath)
        scheme = read_json(qpath.with_suffix('.json')).get('scheme', 'all')
        found.append((f'bert-int8 ({scheme})', file_mb(qpath),
                      lambda texts, m=qmodel, t=qtokenizer: predict_proba(m, t, texts, settings, 'cpu')))
    for name in extra_runs:
        extra = run_dir(name)
        emodel, etokenizer = load_run(extra, 'cpu')
        found.append((extra.name, file_mb(*(extra / weight for weight in WEIGHT_FILES)),
                      lambda texts, m=emodel, t=etokenizer, s=run_settings(extra): predict_proba(m, t, texts, s, 'cpu')))
    for folder in sorted(conf.model_dir.glob('bilstm-*')):
        if not (folder / 'student.pt').exists():
            continue
        student, stokenizer, spec = load_student(folder, 'cpu')
        found.append((folder.name, file_mb(folder / 'student.pt'),
                      lambda texts, m=student, t=stokenizer, s=spec: student_proba(m, t, texts, s, 'cpu')))
    return found


def main():
    """
    跟之前的几个main类似都是命令行定义，找文件路径，定义好用的变量，空列表，字典
    拼凑流程，调用函数，需要保存的打分的打印的就调用common里的函数
    """
    conf = Config()
    parser = argparse.ArgumentParser(description='Test Macro-F1, size and CPU latency of the full and compressed models')
    parser.add_argument('--run', default=None, help='teacher run under 04-bert/models; default is best_run.txt')
    parser.add_argument('--tolerance', type=float, default=0.005,
                        help='a compressed model is recommended only if its Macro-F1 drop is at most this '
                             'and it is more than 1.2x faster on CPU')
    parser.add_argument('--extra-runs', nargs='+', default=[],
                        help='other runs under 04-bert/models to compare, e.g. rbt3-s42')
    args = parser.parse_args()
    try:
        (test_path,) = require_splits('test')
        path = run_dir(args.run)
        for name in args.extra_runs:
            run_dir(name)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    torch.manual_seed(conf.seed)
    test = load_split(test_path)
    labels = run_labels(path)
    texts = list(test['text'])
    sample = texts[:conf.latency_samples]
    rows = []
    for name, size, predict in candidates(conf, path, args.extra_runs):
        probs = predict(texts)
        f1 = metrics_from_probs(test['label'], probs, labels)['macro_f1']
        rows.append({'model': name, 'test_macro_f1': f1, 'size_mb': size, 'cpu_latency_ms': latency_ms(predict, sample)})
        print(f'  measured {name}')
    reference = rows[0]
    print(f"\nTeacher run {path.name}, test rows {len(test)}, latency over {len(sample)} single-text requests on CPU")
    print(f"  {'model':<26} {'Macro-F1':>8} {'drop':>7} {'size MB':>8} {'CPU ms':>7} {'speedup':>7}")
    for row in rows:
        row['f1_drop'] = reference['test_macro_f1'] - row['test_macro_f1']
        row['speedup'] = reference['cpu_latency_ms'] / row['cpu_latency_ms']
        print(f"  {row['model']:<26} {row['test_macro_f1']:>8.4f} {row['f1_drop']:>7.4f} {row['size_mb']:>8.1f} "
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
