import jieba
from config import Config
import os

conf = Config()
train_data_file = conf.train_data_path
test_data_file = conf.test_data_path
dev_data_file = conf.dev_data_path
if (
        not os.path.exists(train_data_file)
        or not os.path.exists(test_data_file)
        or not os.path.exists(dev_data_file)
):
    print("Data files not found. Please check the file paths.")
    raise SystemExit
if conf.use_char_segmentation:
    mode = 'char'
else:
    mode = 'jieba'
preprocessed_train_data_path = os.path.join(
    conf.preprocess_data,
    f'train_ft_{mode}.txt'
)
preprocessed_test_data_path = os.path.join(
    conf.preprocess_data,
    f'test_ft_{mode}.txt'
)
preprocessed_dev_data_path = os.path.join(
    conf.preprocess_data,
    f'dev_ft_{mode}.txt'
)
with open(conf.class_data_path, 'r', encoding='utf-8') as f:
    labels = f.read().strip().split()
idx2label = dict(enumerate(labels))


def preprocess(data_file, save_path):
    count = 0
    with open(data_file, 'r', encoding='utf-8') as fr:
        with open(save_path, 'w', encoding='utf-8') as fw:
            for line in fr:
                line = line.strip()
                if not line:
                    continue
                text, label_idx = line.split('\t')
                label_text = idx2label[int(label_idx)]
                label_name = f'__label__{label_text}'
                if conf.use_char_segmentation:
                    words_list = list(text)
                else:
                    words_list = jieba.lcut(text)
                text_preprocessed = ' '.join(words_list)
                result_line = f'{label_name} {text_preprocessed}'
                fw.write(result_line + '\n')
                count += 1
    print(f'Preprocessed {count} lines and saved to {save_path}')


preprocess(
    train_data_file,
    preprocessed_train_data_path
)
preprocess(
    test_data_file,
    preprocessed_test_data_path
)
preprocess(
    dev_data_file,
    preprocessed_dev_data_path
)
