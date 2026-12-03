import time
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from config import Config

conf = Config()


def get_time_diff(start_time):
    return (time.time() - start_time) * 1000


def load_raw_data(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc='Loading Data'):
            line = line.strip()
            if not line:
                continue
            text, label = line.rsplit('\t', 1)
            data.append((text, int(label)))
    return data


class TextDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text, label = self.data[idx]
        return text, label


def collate_fn(batch):
    texts = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    encoded = conf.tokenizer(
        texts,
        padding=True,
        return_tensors='pt'
    )
    input_ids = encoded['input_ids']
    attention_mask = encoded['attention_mask']
    labels = torch.tensor(labels, dtype=torch.long)
    return input_ids, attention_mask, labels


def build_dataloader():
    train_data = load_raw_data(conf.train_path)
    dev_data = load_raw_data(conf.dev_path)
    test_data = load_raw_data(conf.test_path)
    train_dataset = TextDataset(train_data)
    dev_dataset = TextDataset(dev_data)
    test_dataset = TextDataset(test_data)
    train_loader = DataLoader(
        train_dataset,
        batch_size=conf.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=conf.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=conf.batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    return train_loader, dev_loader, test_loader


if __name__ == '__main__':
    start_time = time.time()
    train_loader, dev_loader, test_loader = build_dataloader()
    print(f'num of train data: {len(train_loader.dataset)}')
    print(f'num of batch size: {len(train_loader)}')
    input_ids, attention_mask, labels = next(iter(train_loader))
    print(f'input_ids shape: {input_ids.shape}')
    print(f'attention_mask shape: {attention_mask.shape}')
    print(f'labels shape: {labels.shape}')
    print(f'labels: {labels}')
    print(f'time cost: {get_time_diff(start_time)}ms')
