import pandas as pd
import jieba
from config import Config


def preprocess(input_path, output_path):
    df = pd.read_csv(
        input_path,
        sep='\t',
        names=['text', 'label']
    )
    print(f'first five rows of data: \n{df.head()}')
    df['words'] = df['text'].apply(lambda text: ' '.join(jieba.lcut(text)))
    print(f'after cut:\n{df.head()}')
    df.to_csv(
        output_path,
        index=False
    )


if __name__ == '__main__':
    conf = Config()
    preprocess(conf.train_path, conf.preprocess_train_path)
    preprocess(conf.test_path, conf.preprocess_test_path)
    preprocess(conf.dev_path, conf.preprocess_dev_path)
