import time

import requests

from config import Config

conf = Config()

try:
    health = requests.get(f'{conf.api_url}/api/health', timeout=10).json()
except requests.RequestException as exc:
    raise SystemExit(f'API is not reachable at {conf.api_url}: {exc}. Start it with `python api.py`.')
print(f"run: {health['run']}")
print(f"backends: {list(health['backends'])}")

for backend in health['backends']:
    for expected, text in conf.examples.items():
        start = time.time()
        response = requests.post(f'{conf.api_url}/api/predict', json={'text': text, 'backend': backend}, timeout=60)
        elapsed = (time.time() - start) * 1000
        if response.status_code != 200:
            print(f"{backend:<10} error {response.status_code}: {response.json()['error']}")
            continue
        result = response.json()
        mark = 'ok ' if result['label'] == expected else 'MISS'
        print(f"{backend:<10} {mark} expected {expected:<7} got {result['label']:<7} "
              f"{result['confidence']:.3f}  request {elapsed:.1f} ms")

response = requests.post(f'{conf.api_url}/api/predict', json={'text': '   '}, timeout=10)
print(f'empty text -> {response.status_code} {response.json()}')
