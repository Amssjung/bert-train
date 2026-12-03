import torch.nn as nn
from transformers import BertModel
from config import Config
from utils import build_dataloader

conf = Config()


class BertClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(conf.bert_path)
        self.fc = nn.Linear(conf.hidden_size, conf.num_classes)

    def forward(self, input_ids, attention_mask):
        output = self.bert(input_ids, attention_mask)
        pooled = output.pooler_output
        logits = self.fc(pooled)
        return logits


if __name__ == '__main__':
    train_dataloader, _, _ = build_dataloader()
    input_idx, attention_mask, labels = next(iter(train_dataloader))
    model = BertClassifier()
    output = model(input_idx, attention_mask)
    result = nn.functional.softmax(output, dim=1)
    print(result)
