import pandas as pd
from collections import Counter
from config import Config

config = Config()
file_path = config.train_data_path
data = pd.read_csv(file_path, sep='\t', names=['text', 'label'])
print('first five rows:')
print(data.head(5))
print(f'total number of samples: {len(data)}')
label_counts = Counter(data['label'])
for label, count in label_counts.items():
    print(f'label {label}: {count} samples')
total_rows = len(data)
print('\nlabel percent')
for label, count in label_counts.items():
    percent = (count / total_rows) * 100
    print(f'label{label}:{percent:.2f}%')
data['text_length'] = data['text'].str.len()
print('\ntext length first ten:')
print(data[['text', 'text_length']].head(10))
print('\ntext length summary:')
print(f'average text length: {data["text_length"].mean():.2f}')
print(f'standard deviation of text length: {data["text_length"].std():.2f}')
print(f'max text length: {data["text_length"].max()}')
print(f'min text length: {data["text_length"].min()}')
