import fasttext
import jieba

model = fasttext.load_model('./saved/ft_jieba_autotune_2026-11-30.bin')


def predict(data):
    words = ' '.join(jieba.lcut(data['text']))
    y_pred = model.predict(words)
    pred_label = y_pred[0][0][9:]
    data['pred_class'] = pred_label
    return data


data = {"text": "中华女子学院：本科层次仅1专业招男生"}
print(predict(data))
