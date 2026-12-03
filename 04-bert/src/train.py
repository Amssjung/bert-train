import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm
from sklearn.metrics import (
    classification_report,
    f1_score,
    accuracy_score,
    precision_score
)
from bert_classifier import BertClassifier
from utils import build_dataloader
from config import Config

conf = Config()


def model2train():
    train_loader, dev_loader, _ = build_dataloader()
    device = conf.device
    model = BertClassifier().to(device)
    optimizer = AdamW(model.parameters(), conf.learning_rate)
    loss_fn = nn.CrossEntropyLoss()
    best_f1_dev = 0.0
    for epoch in range(conf.num_epochs):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{conf.num_epochs}")
        for idx, batch in enumerate(pbar):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            logits = model(input_ids, attention_mask)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pbar.set_postfix(
                {
                    "loss": f'{loss.item():.4f}',
                    "acc": f'{correct / total:.4f}',
                }
            )
        f1, acc, _, _ = model2dev(model, dev_loader, device)
        if f1 > best_f1_dev:
            best_f1_dev = f1
            torch.save(model.state_dict(), conf.model_save_path)


def model2dev(model, data_loader, device):
    model.eval()
    dev_preds, dev_labels = [], []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            input_ids, attention_mask, labels = [x.to(device) for x in batch]
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=-1)
            dev_preds.append(preds)
            dev_labels.append(labels)
    dev_preds = torch.cat(dev_preds).cpu().numpy()
    dev_labels = torch.cat(dev_labels).cpu().numpy()
    f1 = f1_score(
        dev_labels,
        dev_preds,
        average='macro'
    )
    acc = accuracy_score(dev_labels, dev_preds)
    precision = precision_score(dev_labels, dev_preds, average='macro')
    report = classification_report(dev_labels, dev_preds)
    return f1, acc, precision, report


if __name__ == '__main__':
    model2train()
