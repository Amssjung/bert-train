from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer

from common.encoding import encode_texts
from common.io import read_json, write_json


class BiLSTMClassifier(nn.Module):
    """
    蒸馏用的学生模型：词向量 -> 双层双向 LSTM -> 有效位置的平均池化 + 最大池化 -> 全连接
    1. 用 pack_padded_sequence，LSTM 不会读到补齐的 [PAD]
    这里只按attention_mask的真实长度打包，padding的部分不计算
    2. 不取 lstm_output[:, -1]，右侧补齐时短句的最后一个位置是 [PAD]，取到的不是句子信息
    这里改成在attention_mask=1的地方做池化
    这边不用其实也可以，难得跑而且效果其实也不是很好
    """

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, num_classes, dropout, pad_id=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_id)
        # 词嵌入，样本，词向量维度
        self.lstm = nn.LSTM(
            input_size=embed_size,  # 嵌入出来的维度
            hidden_size=hidden_size,  # 输出的维度，或者说是隐藏层维度
            num_layers=num_layers,  # 层数
            bidirectional=True,  # 两边都走
            batch_first=True,  # batch_size丢到第一个
            dropout=dropout if num_layers > 1 else 0.0,  # 只有一层就不丢
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 4, num_classes)  # 两层双向

    def forward(self, input_ids, attention_mask):
        lengths = attention_mask.sum(dim=1).clamp(min=1).cpu()
        # 按列求和得到句子总长度，.clamp是限制长度最小值，正常是有前后两个标识
        # 除非全0，那也会有padding打一个长度,一定要丢到cpu上
        embed = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(embed, lengths, batch_first=True, enforce_sorted=False)
        # 打包成序列往后丢，enforce_sorted允许乱序，因为dataloader的shuffle我们开了True
        output, _ = self.lstm(packed)  # 拿出来的序列即可，最后一个输出不需要
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=input_ids.size(1))
        # 解回来，还是只要解回来的张量，返回的长度丢掉
        mask = attention_mask.unsqueeze(-1).to(output.dtype)  # 扩一维
        # 这里只有batch_size*seq_length，池化相乘差一维
        mean_pool = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        max_pool = output.masked_fill(mask == 0, -1e4).max(dim=1).values
        # 给小值是怕有负的，只给0也会比负的大，拿出来就不是真实值
        hidden = self.dropout(torch.cat([mean_pool, max_pool], dim=-1))
        # 先拼后丢
        return self.fc(hidden)


def save_student(folder, model, tokenizer, spec):
    """
    保存学生模型
    :param folder: 目录
    :param model: lstm
    :param tokenizer: 分词
    :param spec: json or ...
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / 'student.pt')
    tokenizer.save_pretrained(folder)
    write_json(folder / 'student_config.json', spec)


def load_student(folder, device):
    """
    加载学生模型
    """
    folder = Path(folder)
    spec = read_json(folder / 'student_config.json')
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = BiLSTMClassifier(
        vocab_size=spec['vocab_size'],
        embed_size=spec['embed_size'],
        hidden_size=spec['hidden_size'],
        num_layers=spec['num_layers'],
        num_classes=len(spec['labels']),
        dropout=spec['dropout'],
        pad_id=spec['pad_id'],
    )
    model.load_state_dict(torch.load(folder / 'student.pt', map_location=device))
    model.to(device).eval()
    return model, tokenizer, spec


@torch.no_grad()
def student_proba(model, tokenizer, texts, spec, device, batch_size=128):
    model.eval()
    outputs = []
    texts = list(texts)
    for start in range(0, len(texts), batch_size):
        encoded = encode_texts(
            tokenizer,
            texts[start:start + batch_size],
            max_length=spec['max_length'],
            truncation=spec['truncation'],
            head_ratio=spec['head_ratio'],
        )
        logits = model(encoded['input_ids'].to(device), encoded['attention_mask'].to(device))
        outputs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not outputs:
        return np.zeros((0, len(spec['labels'])), dtype=np.float32)
    return np.concatenate(outputs)
