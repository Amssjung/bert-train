import torch
from bert_classifier import BertClassifier
from config import Config
from train import model2dev
from utils import build_dataloader

conf = Config()
device = 'cpu'
model = BertClassifier()
model_path = conf.model_save_path
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)
print(quantized_model)
train_loader, dev_loader, test_loader = build_dataloader()
f1, acc, precision, report = model2dev(quantized_model, dev_loader, device)
print(f'F1: {f1}, Acc: {acc}, Precision: {precision}, Report: {report}')
