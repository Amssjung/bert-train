from dotenv import load_dotenv
from openai import OpenAI
from config import Config
import time
import os
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

load_dotenv()
conf = Config()
with open(conf.class_file, 'r', encoding='utf-8') as f:
    label_list = f.read().split()
id2name = dict(enumerate(label_list))
name2id = {name: idx for idx, name in id2name.items()}
client = OpenAI(
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('base_url')
)


def model2pred(text):
    with open(conf.prompt_path, 'r', encoding='utf-8') as f:
        system_prompt = f.read().strip()
    start_time = time.time()
    response = client.chat.completions.create(
        model='deepseek-v4-pro',
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': text}
        ],
        stream=False
    )
    result = response.choices[0].message.content.strip()
    total_time = (time.time() - start_time) * 1000
    return result, total_time


def model2dev(dev_data):
    preds, labels = [], []
    start_time = time.time()
    with open(dev_data, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(tqdm(f, desc='predicting')):
            text, label = line.strip().rsplit('\t', 1)
            result, _ = model2pred(text)
            name = result.replace('：', ':').split(':')[-1].strip()
            print(f'model predict result:  {name} VS. true label:  {id2name[int(label)]}')
            pred = name2id.get(name, -1)
            preds.append(pred)
            labels.append(int(label))
            if idx == 10:
                break
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average='macro')
    report = classification_report(labels, preds)
    return acc, f1, report


if __name__ == '__main__':
    f1, acc, report = model2dev(conf.dev_path)
    print(report)
