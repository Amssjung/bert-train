import torch
from transformers.models import (
    BertModel,
    BertTokenizer,
    BertConfig
)


class Config:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_path = '../../01-data/data'
        self.train_path = self.data_path + '/train.txt'
        self.dev_path = self.data_path + '/dev.txt'
        self.test_path = self.data_path + '/test.txt'
        self.class_path = self.data_path + '/class.txt'
        with open(self.class_path, 'r', encoding='utf-8') as f:
            self.class_list = f.read().split()
        self.model_name = 'bert'
        self.bert_path = '../bert-base-chinese'
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.bert_config = BertConfig.from_pretrained(self.bert_path)
        self.hidden_size = self.bert_config.hidden_size
        self.model_save_path = '../saved/best_model.pt'
        self.num_classes = len(self.class_list)
        self.num_epochs = 5
        self.batch_size = 256
        self.pad_size = 38
        self.learning_rate = 5e-5
        self.quantized_model_save_path = '../saved/bert_quantized.pt'


if __name__ == '__main__':
    conf = Config()
    print(conf.class_list)
