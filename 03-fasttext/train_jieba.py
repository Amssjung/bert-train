import fasttext
from config import Config
import datetime

conf = Config()
current_time = datetime.datetime.now().date().today().strftime("%Y-%m-%d")
TRAIN_PATH = './data/train_ft_jieba.txt'
TEST_PATH = './data/test_ft_jieba.txt'


def train_default():
    model = fasttext.train_supervised(input=TRAIN_PATH)
    model_save_path = conf.ft_model_save_path + f'/ft_jieba_{str(current_time)}.bin'
    model.save_model(model_save_path)
    y_pred = model.predict('揭秘 诱发 沪市 B股 暴跌 三大 原因')
    print(y_pred)
    print(f'model vocab first 50:\n{model.words[:50]}')
    print(f"shortness for [美丽]:\n{model.get_nearest_neighbors('美丽')}")
    print(f"vocab vector for [美丽]:\n{model.get_word_vector('美丽')}")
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
    model_save_path = conf.ft_model_save_path + f'/ft_jieba_autotune_{str(current_time)}.bin'
    model.save_model(model_save_path)
    y_pred = model.predict('名师 详解 考研 复试 英语听力 备考 策略')
    print(y_pred)
    print(f"shortness for [美]:\n{model.get_nearest_neighbors('美')}")
    print(f'vocab vector for [美]:\n{model.get_word_vector("美")}')
    result = model.test(TEST_PATH)
    print(result)


if __name__ == '__main__':
    train_autotune()
