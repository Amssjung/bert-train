import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common.encoding import encode_texts


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def label_maps(labels):
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    return label_to_id, id_to_label


def class_weights(frame, labels):
    """
    总样本数 / (类别数 * 该类样本数)：样本少的类别权重大
    """
    counts = frame['label'].value_counts()
    total = len(frame)
    values = [total / (len(labels) * int(counts.get(label, 1))) for label in labels]
    return torch.tensor(values, dtype=torch.float)


class StyleDataset(Dataset):
    def __init__(self, texts, label_ids):
        self.texts = [str(text) for text in texts]
        self.label_ids = [int(label_id) for label_id in label_ids]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.label_ids[index]


def make_collate(tokenizer, conf):
    """
    DataLoader 只会把 batch 一个参数传给 collate，tokenizer 和截断参数用闭包带进去
    """

    def collate(batch):
        texts, label_ids = zip(*batch)
        encoded = encode_texts(
            tokenizer,
            texts,
            max_length=conf.max_length,
            truncation=conf.truncation,
            head_ratio=conf.head_ratio,
        )
        encoded['labels'] = torch.tensor(label_ids, dtype=torch.long)
        return encoded

    return collate


def make_loader(frame, label_to_id, tokenizer, conf, shuffle):
    label_ids = [label_to_id[label] for label in frame['label']]
    dataset = StyleDataset(frame['text'], label_ids)
    return DataLoader(
        dataset,
        batch_size=conf.batch_size,
        shuffle=shuffle,
        collate_fn=make_collate(tokenizer, conf),
    )
