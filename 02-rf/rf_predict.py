import pandas as pd
import pickle
from config import Config
from sklearn.metrics import classification_report

pd.set_option('display.max_columns', None)
conf = Config()


def evaluate():
    dev_df = pd.read_csv(conf.preprocess_dev_path)
    print(dev_df.head())
    with open(conf.rf_model_save_path + '/rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(conf.rf_model_save_path + '/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    dev_features = tfidf.transform(dev_df['words'])
    dev_preds = model.predict(dev_features)
    report = classification_report(
        dev_df['label'],
        dev_preds,
        digits=4
    )
    print(report)
    dev_dict = {'words': dev_df['words'], 'prediction': dev_preds}
    dev_df = pd.DataFrame(dev_dict)
    output_path = conf.model_predict_result + '/dev_preds.csv'
    dev_df.to_csv(output_path, index=False)
    print(dev_df.head())


if __name__ == '__main__':
    evaluate()
