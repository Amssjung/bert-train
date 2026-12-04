import threading
import time

import torch

from config import Config
from common.bert_runtime import RUNS_DIR, load_quantized, load_run, predict_proba, run_dir, run_labels, run_settings
from common.bilstm import load_student, student_proba
from common.io import ROOT, read_json
from common.linear import LINEAR_MODEL_PATH, linear_proba, load_linear

COMPRESSION_DIR = ROOT / '05-model-compression' / 'models'
ENSEMBLE_FILE = RUNS_DIR / 'ensemble.json'
BENCHMARK_FILE = COMPRESSION_DIR / 'benchmark.json'


def best_student_dir():
    """
    05 里训练过的学生模型中，验证集 Macro-F1 最高的那个
    """
    scored = []
    for folder in COMPRESSION_DIR.glob('bilstm-*'):
        metrics = folder / 'val_metrics.json'
        if (folder / 'student.pt').exists() and metrics.exists():
            scored.append((read_json(metrics)['macro_f1'], folder))
    return max(scored)[1] if scored else None


class Predictor:
    """
    按需加载模型：第一次用到某个后端时才加载，之后常驻内存
    """

    def __init__(self, conf):
        self.conf = conf
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.lock = threading.Lock()
        self.cache = {}
        self.run = run_dir()
        self.labels = run_labels(self.run)
        self.settings = run_settings(self.run)

    def backends(self):
        """
        当前能用的后端：文件都在才列出来
        """
        found = {'bert': f'MacBERT fp32 ({self.run.name}, {self.device.type})'}
        quantized = COMPRESSION_DIR / f'{self.run.name}-int8.pt'
        if quantized.exists():
            scheme = read_json(quantized.with_suffix('.json')).get('scheme', 'all')
            found['bert-int8'] = f'MacBERT int8 dynamic quantization, {scheme} ({self.run.name}, cpu)'
        student = best_student_dir()
        if student is not None:
            found['bilstm'] = f'BiLSTM student ({student.name}, {self.device.type})'
        if ENSEMBLE_FILE.exists() and LINEAR_MODEL_PATH.exists():
            ensemble = read_json(ENSEMBLE_FILE)
            seeds = len(ensemble.get('runs', [ensemble['run']]))
            weight = ensemble['weight']
            found['ensemble'] = f'MacBERT {seeds} seeds x {weight:.2f} + TF-IDF LR x {1 - weight:.2f}'
        return found

    def _bert(self, path):
        model, tokenizer = load_run(path, self.device)
        settings = run_settings(path)
        return lambda texts: predict_proba(model, tokenizer, texts, settings, self.device)

    def _load(self, backend):
        if backend in self.cache:
            return self.cache[backend]
        if backend == 'bert':
            fn = self._bert(self.run)
        elif backend == 'bert-int8':
            model, tokenizer = load_quantized(self.run, COMPRESSION_DIR / f'{self.run.name}-int8.pt')
            fn = lambda texts: predict_proba(model, tokenizer, texts, self.settings, 'cpu')
        elif backend == 'bilstm':
            model, tokenizer, spec = load_student(best_student_dir(), self.device)
            fn = lambda texts: student_proba(model, tokenizer, texts, spec, self.device)
        elif backend == 'ensemble':
            ensemble = read_json(ENSEMBLE_FILE)
            names = ensemble.get('runs', [ensemble['run']])
            berts = [self._load('bert') if name == self.run.name else self._bert(RUNS_DIR / name) for name in names]
            linear = load_linear()
            weight = ensemble['weight']
            fn = lambda texts: (weight * sum(bert(texts) for bert in berts) / len(berts)
                                + (1 - weight) * linear_proba(linear, texts, self.labels))
        else:
            raise KeyError(backend)
        self.cache[backend] = fn
        return fn

    def predict(self, texts, backend=None):
        backend = backend or self.conf.default_backend
        if backend not in self.backends():
            raise KeyError(f'Backend {backend!r} is not available. Available: {sorted(self.backends())}')
        with self.lock:
            fn = self._load(backend)
            start = time.perf_counter()
            probs = fn(list(texts))
            elapsed = (time.perf_counter() - start) * 1000
        results = []
        for text, row in zip(texts, probs):
            index = int(row.argmax())
            results.append({
                'text': text,
                'label': self.labels[index],
                'display': self.conf.display_names.get(self.labels[index], self.labels[index]),
                'confidence': float(row[index]),
                'probs': {label: float(value) for label, value in zip(self.labels, row)},
            })
        return results, elapsed


if __name__ == '__main__':
    predictor = Predictor(Config())
    print(predictor.backends())
    for backend in predictor.backends():
        results, elapsed = predictor.predict(list(Config().examples.values()), backend)
        print(backend, [item['label'] for item in results], f'{elapsed:.1f} ms')
