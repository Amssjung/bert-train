import json
import random
import sys
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from baseline_2.linear import load_split, metrics_from_predictions, print_metrics
from config import Config

WEIGHT_FILES = 'pytorch_model.bin'


def resolve_model_dir(path):
    """
    :return: 找到放Bert文件的文件夹
    """
    path = Path(path)

    def ready(folder):
        """
        检查文件是否齐全，config和vocab都要有，WEIGHT_FILES中其实有两个
        选一个即可，我只下了一个，这里可以合并，但是如果都下载了，就这么写
        """
        has_vocab = (folder / 'config.json').exists() and (folder / 'vocab.txt').exists()
        has_weights = any((folder / name).exists() for name in WEIGHT_FILES)
        return has_vocab and has_weights

    if ready(path):
        return path
    if not path.exists():
        return None
    matches = [item.parent for item in path.rglob('config.json') if ready(item.parent)]
    # rglob就是在这个文件夹中一直往下找
    if len(matches) == 1:
        return matches[0]
    return None


def label_maps(labels):
    """
    标签和索引变换
    """
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    return label_to_id, id_to_label


def class_weights(frame, labels):
    """
    这里设置训练权重，样本少权重大，反之亦然
    用总样本数/类别数*该类别样本数来表示权重
    """
    counts = frame['label'].astype(str).value_counts()
    total = len(frame)
    n_labels = len(labels)
    values = [total / (n_labels * int(counts[label])) for label in labels]
    return torch.tensor(values, dtype=torch.float)


class StyleDataset(Dataset):
    def __init__(self, texts, label_ids):
        self.texts = [str(text) for text in texts]
        self.label_ids = [int(label_id) for label_id in label_ids]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.label_ids[index]


def make_collate(tokenizer, max_length):
    """
    如果参数都给collate，Dataset调用会报错，他只需要一个参数，所以写个闭包，不影响
    """

    def collate(batch):
        """
        解包，得到样本，交给tokenizer得到编码的样本
        """
        texts, label_ids = zip(*batch)
        encoded = tokenizer(
            list(texts),
            padding=True,  # 补齐
            truncation=True,  # 截断
            max_length=max_length,  # 最大字数
            return_tensors='pt'
        )
        encoded['labels'] = torch.tensor(label_ids, dtype=torch.long)
        return encoded

    return collate


def make_loader(frame, label_to_id, tokenizer, conf, shuffle):
    """
    先全部转换成索引，然后包成Dataset，最后返回Dataloader
    """
    label_ids = [label_to_id[str(label)] for label in frame['label']]
    dataset = StyleDataset(frame['text'], label_ids)
    return DataLoader(
        dataset,
        batch_size=conf.bert_batch_size,
        shuffle=shuffle,
        collate_fn=make_collate(tokenizer, conf.bert_max_length)
    )


def set_seed(seed):
    """
    固定所有随机种子
    """
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate(step, total_steps, base_lr):
    """
    学习率动态调整
    """
    warmup = max(1, int(total_steps * 0.1))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    remain = max(1, total_steps - warmup)
    return base_lr * max(0, total_steps - step) / remain


def train_one_epoch(model, loader, criterion, optimizer, device, base_lr, step, total_steps):
    """
    从batch中取标签索引并从batch中删掉，然后把input_ids,attention_mask放到device里去
    调整学习率，清零传播损失反向...
    """
    model.train()
    for batch in loader:
        labels = batch.pop('labels').to(device)
        batch = {name: value.to(device) for name, value in batch.items()}
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(step, total_steps, base_lr)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**batch).logits
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
    return step


def predict_frame(model, loader, id_to_label, device):
    """
    进入评估，定义空列表，拿出真实标签和预测标签放进去
    """
    model.eval()
    true_ids = []
    pred_ids = []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop('labels').to(device)
            batch = {name: value.to(device) for name, value in batch.items()}
            pred = model(**batch).logits.argmax(dim=-1)
            true_ids.extend(labels.cpu().tolist())
            pred_ids.extend(pred.cpu().tolist())
        y_true = [id_to_label[index] for index in true_ids]
        y_pred = [id_to_label[index] for index in pred_ids]
        return y_true, y_pred


def fine_tune(model, tokenizer, train, val, conf, device):
    """
    整理两个转换放到device里，整理训练和验证集以及权重，定义损失函数和优化器
    定义各参数，走一个训练流程，返回最佳指标
    """
    label_to_id, id_to_label = label_maps(conf.labels)
    model.config.label2id = label_to_id
    model.config.id2label = {str(index): label for index, label in id_to_label.items()}
    model.to(device)
    train_loader = make_loader(train, label_to_id, tokenizer, conf, shuffle=True)
    val_loader = make_loader(val, label_to_id, tokenizer, conf, shuffle=False)
    weights = class_weights(train, conf.labels).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=conf.bert_lr,
        weight_decay=conf.bert_weight_decay,
    )
    total_steps = max(1, conf.bert_epochs * len(train_loader))
    best_f1 = -1.0
    best_state = None
    best_metrics = None
    stale_epochs = 0
    step = 0
    for epoch in range(1, conf.bert_epochs + 1):
        step = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            conf.bert_lr,
            step,
            total_steps,
        )
        y_true, y_pred = predict_frame(model, val_loader, id_to_label, device)
        metrics = metrics_from_predictions(y_true, y_pred, conf.labels)
        print(f"Epoch {epoch}: val Macro-F1 {metrics['macro_f1']:.4f}")
        if metrics["macro_f1"] > best_f1:
            best_f1 = metrics["macro_f1"]
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_metrics = metrics
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= conf.bert_patience:
                print(f"Stopped after epoch {epoch}. Best val Macro-F1 {best_f1:.4f}")
                break

    model.load_state_dict(best_state)
    return best_metrics


def main():
    """
    拼流程
    """
    conf = Config()
    train_path = conf.processed_dir / "train.csv"
    val_path = conf.processed_dir / "val.csv"
    if not train_path.exists() or not val_path.exists():
        print("Missing train.csv or val.csv. Run python prepare.py first.", file=sys.stderr)
        return 1
    model_dir = resolve_model_dir(conf.bert_model_path)
    if model_dir is None:
        print(f"MacBERT weights not found at {conf.bert_model_path}", file=sys.stderr)
        print(
            "Point bert_model_path at the folder that contains config.json, vocab.txt, and pytorch_model.bin.",
            file=sys.stderr,
        )
        return 1
    set_seed(conf.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_dir}")
    print(f"Device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=len(conf.labels),
    )
    train = load_split(train_path)
    val = load_split(val_path)
    metrics = fine_tune(model, tokenizer, train, val, conf, device)
    conf.bert_output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(conf.bert_output_path)
    tokenizer.save_pretrained(conf.bert_output_path)
    conf.bert_metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_metrics(metrics, heading="Validation MacBERT")
    for title, path in (
            ("Logistic regression", conf.baseline_metrics_path),
            ("fastText", conf.fasttext_metrics_path),
    ):
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            print(f"{title} Macro-F1: {previous['macro_f1']:.4f}")
    print(f"MacBERT Macro-F1: {metrics['macro_f1']:.4f}")
    print(f"\nSaved model to {conf.bert_output_path}")
    print(f"Saved metrics to {conf.bert_metrics_path}")
    print("test.csv was not used.")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
