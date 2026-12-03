import torch
from transformers.models import BertModel, BertTokenizer, BertConfig


class Config:
    def __init__(self):
        self.data_path = '../01-data/data'
        self.train_path = self.data_path + '/train.txt'
        self.dev_path = self.data_path + '/dev.txt'
        self.test_path = self.data_path + '/test.txt'
        self.class_path = self.data_path + '/class.txt'
        self.class_list = [line.strip() for line in open(self.class_path, 'r', encoding='utf-8')]
        self.class_num = len(self.class_list)
        self.model_save_path = '../04-bert/saved/best_model.pt'
        self.distill_model_save_dir = './saved'
        self.distill_h_model_save_path = self.distill_model_save_dir + 'distill_lstm_h.pt'
        self.distill_s_model_save_path = self.distill_model_save_dir + 'distill_lstm_s.pt'
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_epochs = 10
        self.batch_size = 256
        self.pad_size = 32
        self.learning_rate = 5e-5
        self.bert_path = '../04-bert/bert-base-chinese'
        self.bert_model = BertModel.from_pretrained(self.bert_path)
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        self.bert_config = BertConfig.from_pretrained(self.bert_path)
        self.hidden_size = self.bert_config.hidden_size
        self.embed_size = 256
        self.hidden_size_lstm = 512
        self.num_layers = 2
        self.dropout = 0.3
        self.save_model_path = 'saved'


if __name__ == '__main__':
    conf = Config()
    print(conf.bert_config)
    print(conf.train_path)
