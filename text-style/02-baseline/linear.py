import argparse
import sys

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from config import Config
from common.features import StyleFeatures
from common.io import load_split, read_labels, require_splits, save_probs, write_json
from common.linear import linear_proba
from common.metrics import metrics_from_probs, print_metrics


def build_model(conf, style_features=False):
    """
    字符 2-4 gram 的 TF-IDF，可选再拼上 13 维风格特征，最后接 LR
    风格特征量纲不同，先标准化，否则 LR 的正则对它们不公平
    """
    vectorizer = TfidfVectorizer(
        analyzer='char',  # 按字切
        ngram_range=conf.ngram_range,  # 取range中的字数片段
        min_df=conf.min_df,  # 片段至少在min_df条训练文本中出现过
        max_features=conf.max_features,  # 片段太多只留重要的max个
        sublinear_tf=True  # 在一句出现的重复片段，次数要取对数再加1，以防认为其很重要
    )
    if style_features:
        features = FeatureUnion([
            ('tfidf', vectorizer),
            ('style', Pipeline([('extract', StyleFeatures()), ('scale', StandardScaler())])),
        ])  # 包中的类功能，意思是前面给名称，后面给转换器，pipeline是打包成按顺序执行的流程
    else:  # 不加风格特征就正常走模型
        features = vectorizer
    classifier = LogisticRegression(
        C=conf.C,
        class_weight='balanced',  # 结合样本多少取权重，样本少，权重大，反之亦然
        solver='lbfgs',
        max_iter=3000,
        random_state=conf.seed
    )
    return Pipeline([('features', features), ('clf', classifier)])


def parse_args(conf):
    """
    这里是自己定义参数，通过命令行传入，其实不写也行
    就手动调参加参也可以，但这个在维护的时候可能会好一些
    """
    parser = argparse.ArgumentParser(description='TF-IDF + logistic regression baseline')
    parser.add_argument('--style', action='store_true',
                        help='add the 13 handcrafted style features (lowered val Macro-F1 on zh.csv)')
    parser.add_argument('--C', type=float, default=conf.C, help='inverse regularization strength')
    return parser.parse_args()


def main():
    """
    这里就是一套流程，拿到数据，定义模型，训练，预测，打分，保存
    """
    conf = Config()
    args = parse_args(conf)
    conf.C = args.C
    try:
        train_path, val_path = require_splits('train', 'val')
        labels = read_labels()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    train = load_split(train_path)
    val = load_split(val_path)
    model = build_model(conf, style_features=args.style)
    model.fit(train['text'], train['label'])
    probs = linear_proba(model, val['text'], labels)
    metrics = metrics_from_probs(val['label'], probs, labels)
    metrics['style_features'] = args.style
    metrics['C'] = conf.C
    conf.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, conf.model_path)
    write_json(conf.metrics_path, metrics)
    save_probs(conf.val_probs_path, probs)
    title = 'TF-IDF + style features' if args.style else 'TF-IDF'
    print_metrics(metrics, heading=f'Validation logistic regression ({title})')
    print(f'\nSaved model to {conf.model_path}')
    print(f'Saved metrics to {conf.metrics_path}')
    print('test.csv was not used')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
