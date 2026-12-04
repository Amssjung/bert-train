from flask import Flask, jsonify, request, send_from_directory

from config import Config
from predictor import BENCHMARK_FILE, ENSEMBLE_FILE, Predictor
from common.io import ROOT, read_json

conf = Config()
app = Flask(__name__, static_folder=None)
predictor = Predictor(conf)


def error(message, status=400):
    return jsonify({'error': message}), status


def read_backend(payload):
    backend = payload.get('backend') or conf.default_backend
    if backend not in predictor.backends():
        raise KeyError(f'Unknown backend {backend!r}. Available: {sorted(predictor.backends())}')
    return backend


def optional_json(path):
    return read_json(path) if path.exists() else None


@app.get('/api/health')
def health():
    return jsonify({
        'status': 'ok',
        'run': predictor.run.name,
        'labels': predictor.labels,
        'display_names': conf.display_names,
        'backends': predictor.backends(),
        'default_backend': conf.default_backend,
        'examples': conf.examples,
        'max_chars': conf.max_chars,
        'max_batch': conf.max_batch,
    })


@app.get('/api/models')
def models():
    """
    模型页需要的全部信息：当前 run 的训练设置、验证/测试指标、融合、压缩对比、基线
    """
    run = predictor.run
    linear = optional_json(ROOT / '02-baseline' / 'models' / 'linear_val_metrics.json')
    fasttext = optional_json(ROOT / '03-fasttext' / 'models' / 'fasttext_val_metrics.json')
    return jsonify({
        'run': run.name,
        'train_args': optional_json(run / 'train_args.json'),
        'val': optional_json(run / 'val_metrics.json'),
        'test': optional_json(run / 'test_metrics.json'),
        'ensemble': optional_json(ENSEMBLE_FILE),
        'benchmark': optional_json(BENCHMARK_FILE),
        'baselines': {
            'linear': linear['macro_f1'] if linear else None,
            'fasttext': fasttext['macro_f1'] if fasttext else None,
        },
    })


@app.get('/api/benchmark')
def benchmark():
    if not BENCHMARK_FILE.exists():
        return error('No benchmark yet. Run `python benchmark.py` in 05-model-compression.', 404)
    return jsonify(read_json(BENCHMARK_FILE))


@app.post('/api/predict')
def predict_api():
    payload = request.get_json(silent=True) or {}
    text = str(payload.get('text', '')).strip()
    if not text:
        return error('text is empty')
    if len(text) > conf.max_chars:
        return error(f'text is longer than {conf.max_chars} characters')
    try:
        backend = read_backend(payload)
    except KeyError as exc:
        return error(str(exc))
    results, elapsed = predictor.predict([text], backend)
    return jsonify({**results[0], 'backend': backend, 'model_time_ms': elapsed})


@app.post('/api/predict_batch')
def predict_batch_api():
    payload = request.get_json(silent=True) or {}
    texts = payload.get('texts')
    if not isinstance(texts, list) or not texts:
        return error('texts must be a non-empty list')
    if len(texts) > conf.max_batch:
        return error(f'at most {conf.max_batch} texts per request')
    texts = [str(text)[:conf.max_chars] for text in texts]
    try:
        backend = read_backend(payload)
    except KeyError as exc:
        return error(str(exc))
    results, elapsed = predictor.predict(texts, backend)
    return jsonify({'results': results, 'backend': backend, 'model_time_ms': elapsed})


@app.get('/')
@app.get('/<path:path>')
def page(path='index.html'):
    """
    前端是 web/ 里的 React 项目，打包到 web/dist 后由这里直接提供
    """
    if path.startswith('api/'):
        return error('Not found', 404)
    if not (conf.web_dir / 'index.html').exists():
        return error('The page is not built. Run `npm install && npm run build` in 06-app/web.', 404)
    if (conf.web_dir / path).is_file():
        return send_from_directory(conf.web_dir, path)
    return send_from_directory(conf.web_dir, 'index.html')


if __name__ == '__main__':
    print(f'Open http://{conf.host}:{conf.port} in a browser')
    app.run(host=conf.host, port=conf.port, threaded=True)
