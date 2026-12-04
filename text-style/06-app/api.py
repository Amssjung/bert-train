from flask import Flask, jsonify, request

from config import Config
from predictor import BENCHMARK_FILE, Predictor
from common.io import read_json

conf = Config()
app = Flask(__name__)
predictor = Predictor(conf)


def error(message, status=400):
    return jsonify({'error': message}), status


def read_backend(payload):
    backend = payload.get('backend') or conf.default_backend
    if backend not in predictor.backends():
        raise KeyError(f'Unknown backend {backend!r}. Available: {sorted(predictor.backends())}')
    return backend


@app.get('/health')
def health():
    return jsonify({
        'status': 'ok',
        'run': predictor.run.name,
        'labels': predictor.labels,
        'display_names': conf.display_names,
        'backends': predictor.backends(),
        'default_backend': conf.default_backend,
        'examples': conf.examples,
    })


@app.get('/benchmark')
def benchmark():
    if not BENCHMARK_FILE.exists():
        return error('No benchmark yet. Run `python benchmark.py` in 05-model-compression.', 404)
    return jsonify(read_json(BENCHMARK_FILE))


@app.post('/predict')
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


@app.post('/predict_batch')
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


if __name__ == '__main__':
    app.run(host=conf.host, port=conf.port, threaded=True)
