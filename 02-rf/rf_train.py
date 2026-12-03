import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from config import Config

pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.max_columns', None)


def train_rf(train_path, stop_words_path, model_save_path):
    df = pd.read_csv(train_path)
    print(df.head())
    df.info()
    words = df['words']
    labels = df['label']
    x_train, x_test, y_train, y_test = train_test_split(words,
                                                        labels,
                                                        test_size=0.2,
                                                        random_state=42,
                                                        stratify=labels)
    print(len(x_train), len(x_test))
    with open(stop_words_path, 'r', encoding='utf-8') as f:
        stop_words = f.read().split()
    transfer = TfidfVectorizer(stop_words=stop_words)
    x_train = transfer.fit_transform(x_train)
    x_test = transfer.transform(x_test)
    print(f'first data from x_train: \n{x_train[0]}')
    print(f'shape of x_train: {x_train.shape}, '
          f'shape of x_test: {x_test.shape}')
    print(f'sample feature names list:\n{transfer.get_feature_names_out()}')
    # models = RandomForestClassifier()
    # param_grid = {
    #     'n_estimators': [300, 400],
    #     'max_depth': [700, 850, 1000],
    #     'min_samples_split': [6, 7],
    #     'min_samples_leaf': [4, 5]
    # }
    # modelG = GridSearchCV(estimator=models,
    #                       param_grid=param_grid,
    #                       cv=5, n_jobs=-1)
    # modelG.fit(x_train, y_train)
    # print(modelG.best_score_)
    # print(modelG.best_estimator_)
    # print(modelG.best_params_)
    estimator = RandomForestClassifier(n_estimators=400,
                                       max_depth=800,
                                       min_samples_split=6,
                                       min_samples_leaf=5,
                                       random_state=42,
                                       n_jobs=12
                                       )
    estimator.fit(x_train, y_train)
    y_pred = estimator.predict(x_test)
    acc = accuracy_score(y_test, y_pred)
    pre = precision_score(y_test, y_pred, average='macro')
    recall = recall_score(y_test, y_pred, average='macro')
    f1 = f1_score(y_test, y_pred, average='macro')
    report = classification_report(
        y_test,
        y_pred,
        digits=4
    )
    print(
        f'Accuracy: {acc},'
        f' Precision: {pre},'
        f' Recall: {recall}, '
        f'F1: {f1}\n{report}'
    )
    with open(model_save_path + '/rf_model.pkl', 'wb') as f:
        pickle.dump(estimator, f)
    with open(model_save_path + '/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(transfer, f)


if __name__ == '__main__':
    conf = Config()
    train_rf(conf.preprocess_train_path,
             conf.stop_words_path,
             conf.rf_model_save_path)
