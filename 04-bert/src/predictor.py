from utils import get_time_diff
from config import Config
import torch
from bert_classifier import BertClassifier
import time

conf = Config()
device = conf.device
tokenizer = conf.tokenizer
_model = None


def load_model():
    global _model
    if _model is None:
        print('Loading models...')
        model = BertClassifier().to(device)
        state_dict = torch.load(
            conf.model_save_path,
            map_location=device
        )
        model.load_state_dict(state_dict)
        model.eval()
        _model = model
    return _model


def predict(data):
    text = data['text']
    tokenized = tokenizer(text, return_tensors='pt', truncation=True)
    input_ids = tokenized['input_ids'].to(device)
    attention_mask = tokenized['attention_mask'].to(device)
    model = load_model()
    start_time = time.time()
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        pred_id = torch.argmax(logits, dim=-1).item()
    pred_class = conf.class_list[pred_id]
    total_time = get_time_diff(start_time)
    return {
        'text': text,
        'pred_class': pred_class,
        'total_time': total_time
    }


if __name__ == '__main__':
    data = {'text': '调查显示：29.5%的人不满意当年所选高考专业'}
    result = predict(data)
    predict(result)
