import time
import requests

url = 'http://127.0.0.1:8050/predict'
data = {'text': '中国人民公安大学2012年硕士研究生目录及书目'}
start_time = time.time()
try:
    response = requests.post(
        url,
        json=data
    )
    elapsed_time = (time.time() - start_time) * 1000
    print(f'request time: {elapsed_time} ms')
    if response.status_code == 200:
        result = response.json()
        print(f"result: {result['pred_class']}")
    else:
        print(f"Error: {response.status_code},{response.json()['error']}")
except Exception as e:
    print(f'Error: {str(e)}')
