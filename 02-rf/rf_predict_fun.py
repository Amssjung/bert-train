import jieba
import pickle
from config import Config

conf = Config()


def predict(data):
    with open(conf.rf_model_save_path + '/rf_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(conf.rf_model_save_path + '/tfidf_vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
    words = ' '.join(jieba.lcut(data['text']))
    feature = tfidf.transform([words])
    y_pred = model.predict(feature)
    with open(conf.class_path, 'r', encoding='utf-8') as f:
        label_list = [line.strip() for line in f if line.strip()]
    id2class = dict(enumerate(label_list))
    data['pred_class'] = id2class[y_pred[0]]
    return data


if __name__ == '__main__':
    data = {'text': '体验2D巅峰 倚天屠龙记十大创新概览'}
    data = predict(data)
    print(data)
