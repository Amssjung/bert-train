import time
import torch
from bilstm_classifier import BiLSTMClassifier
from config import Config

conf = Config()
device = conf.device
tokenizer = conf.tokenizer
_model = None


def load_model():
    global _model
    if _model is None():
        print("Loading models...")
        model = BiLSTMClassifier().to(device)
        model_path = conf.distill_s_model_save_path
        state_dict = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
        model.load_state_dict(state_dict)
        model.eval()
        _model = model
    return _model


def predict(data):
    text = data['text']
    if not text.strip():
        return {
            'text': text,
            'pred_class': None,
            'total_time': 0.0
        }
    encoded = tokenizer(
        text,
        return_tensors='pt'
    )
    input_ids = encoded['input_ids'].to(device)
    attention_mask = encoded['attention_mask'].to(device)
    model = load_model()
    start_time = time.time()
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        pred_id = torch.argmax(logits, dim=-1).item()
    total_time = (time.time() - start_time) * 1000
    pred_class = conf.class_list[pred_id]
    return {
        'text': text,
        'pred_class': pred_class,
        'total_time': total_time
    }


if __name__ == '__main__':
    sample_data = {'text': '中华女子学院：本科层次仅1专业招男生'}
    result = predict(sample_data)
    print(f'text:{result["text"]}')
    print(f'pred_class:{result["pred_class"]}')
    print(f'total_time:{result["total_time"]:.2f}ms')
