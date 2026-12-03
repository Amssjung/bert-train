import fasttext
from config import Config
import datetime

conf = Config()
current_time = datetime.datetime.now().date().today().strftime("%Y-%m-%d")
TRAIN_PATH = './data/train_ft_char.txt'
TEST_PATH = './data/test_ft_char.txt'


def train_default():
    model = fasttext.train_supervised(input=TRAIN_PATH)
    model_save_path = conf.ft_model_save_path + f'/ft_char_{str(current_time)}.bin'
    model.save_model(model_save_path)
    y_pred = model.predict('体 验 2 D 巅 峰   倚 天 屠 龙 记 十 大 创 新 概 览')
    print(y_pred)
    print(f'model vocab first 50:\n{model.words[:50]}')
    print(f"shortness for [美]:\n{model.get_nearest_neighbors('美')}")
    print(f'vocab vector for [美]:\n{model.get_word_vector("美")}')
    result = model.test(TEST_PATH)
    print(result)


def train_autotune():
    current_time = datetime.datetime.now().date().today().strftime("%Y-%m-%d")
    model = fasttext.train_supervised(
        input=TRAIN_PATH,
        autotuneValidationFile=TEST_PATH,
        autotuneDuration=600,
        thread=1,
        verbose=3
    )
    model_save_path = conf.ft_model_save_path + f'/ft_char_autotune_{str(current_time)}.bin'
    model.save_model(model_save_path)
    sentence = '俄 达 吉 斯 坦 共 和 国 一 名 区 长 被 枪 杀'
    y_pred = model.predict(sentence)
    print(y_pred)
    word = '美'
    print(f"shortness for [{word}]:\n{model.get_nearest_neighbors(word)}")
    print(f'vocab vector for [{word}]:\n{model.get_word_vector(word)}')
    result = model.test(TEST_PATH)
    print(result)


if __name__ == '__main__':
    train_autotune()
