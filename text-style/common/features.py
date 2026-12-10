import math
import re
import unicodedata

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

ZH_PUNCT = set('，。！？、；：“”‘’（）《》【】…—～·')
MODAL_PARTICLES = set('吧呢啊嘛呀哦哈啦嘞咯噢哇呗')
PRONOUNS = set('我你您咱俺他她它')
SENTENCE_END = re.compile(r'[。！？!?；;\n]+')

FEATURE_NAMES = (  # 接下面那个函数的返回值
    'log_length',
    'zh_punct_ratio',
    'ascii_punct_ratio',
    'exclaim_ratio',
    'question_ratio',
    'digit_ratio',
    'latin_ratio',
    'upper_ratio',
    'symbol_ratio',
    'modal_ratio',
    'pronoun_ratio',
    'space_ratio',
    'log_avg_sentence_length',
)


def style_vector(text):
    """
    一条文本的风格统计量：长度、标点、数字/英文占比、语气词、人称代词、平均句长
    这些和主题无关，但能区分电商/新闻/科技/口语的写法
    """
    text = str(text)
    n = max(1, len(text))
    zh_punct = ascii_punct = exclaim = question = 0
    digit = latin = upper = symbol = modal = pronoun = space = 0
    for ch in text:
        if ch in ZH_PUNCT:
            zh_punct += 1
        elif ch.isascii() and not ch.isalnum() and not ch.isspace():
            ascii_punct += 1
        if ch in '!！':
            exclaim += 1
        if ch in '?？':
            question += 1
        if ch.isdigit():
            digit += 1
        if ch.isascii() and ch.isalpha():
            latin += 1
            if ch.isupper():
                upper += 1
        if unicodedata.category(ch) in ('So', 'Sk', 'Cs'):
            symbol += 1
        if ch in MODAL_PARTICLES:
            modal += 1
        if ch in PRONOUNS:
            pronoun += 1
        if ch.isspace():
            space += 1
    sentences = [part for part in SENTENCE_END.split(text) if part.strip()]
    avg_sentence = len(text) / max(1, len(sentences))
    return [
        math.log1p(len(text)),
        zh_punct / n,
        ascii_punct / n,
        exclaim / n,
        question / n,
        digit / n,
        latin / n,
        upper / max(1, latin),
        symbol / n,
        modal / n,
        pronoun / n,
        space / n,
        math.log1p(avg_sentence),
    ]


class StyleFeatures(BaseEstimator, TransformerMixin):
    """
    sklearn 转换器，放进 Pipeline/FeatureUnion 里和 TF-IDF 拼在一起
    放在 common 里是因为 joblib 存模型时记的是模块路径，其他目录加载 LR 模型时也要能导入它
    """

    def fit(self, texts, y=None):
        return self

    def transform(self, texts):
        return np.asarray([style_vector(text) for text in texts], dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)
