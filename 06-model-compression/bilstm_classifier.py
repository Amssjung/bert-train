import torch.nn as nn
from config import Config
from utils import build_dataloader

conf = Config()


class BiLSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=conf.tokenizer.vocab_size,
            embedding_dim=conf.embed_size
        )
        self.lstm = nn.LSTM(
            input_size=conf.embed_size,
            hidden_size=conf.hidden_size_lstm,
            num_layers=conf.num_layers,
            bidirectional=True,
            batch_first=True
        )
        self.fc = nn.Linear(
            in_features=conf.hidden_size_lstm * 2,
            out_features=conf.class_num
        )
        self.dropout = nn.Dropout(p=conf.dropout)

    def forward(self, input_ids, attention_mask, return_hidden=False):
        embed = self.embedding(input_ids)
        attention_mask = attention_mask.unsqueeze(-1)
        embed = embed * attention_mask
        lstm_output, _ = self.lstm(embed)
        hidden = lstm_output[:, -1]
        hidden = self.dropout(hidden)
        logits = self.fc(hidden)
        return logits


if __name__ == '__main__':
    model = BiLSTMClassifier()
    print(model)
    train_loader, _, _ = build_dataloader()
    input_ids, attention_mask, labels = next(iter(train_loader))
    logits = model(input_ids, attention_mask)
    print(logits.shape)
