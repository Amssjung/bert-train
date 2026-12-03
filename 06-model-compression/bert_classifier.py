import torch.nn as nn
from config import Config
from utils import build_dataloader

conf = Config()


class BertClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = conf.bert_model
        self.fc = nn.Linear(conf.hidden_size, conf.class_num)

    def forward(self, input_ids, attention_mask, return_hidden=False):
        output = self.bert(input_ids, attention_mask)
        pooled = output.pooler_output
        logits = self.fc(pooled)
        if return_hidden:
            return logits, pooled
        return logits


if __name__ == '__main__':
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    inputs, mask, labels = next(iter(train_dataloader))
    model = BertClassifier()
    out = model(inputs, mask)
    out = nn.functional.softmax(out, dim=-1)
    print(out)
    print(out.shape)
