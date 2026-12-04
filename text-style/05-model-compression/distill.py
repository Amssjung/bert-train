import argparse
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from common.bert_runtime import load_run, run_dir, run_labels, run_settings
from common.bilstm import BiLSTMClassifier, save_student, student_proba
from common.encoding import encode_texts
from common.io import load_split, require_splits, write_json
from common.metrics import metrics_from_probs, print_metrics

MODES = {
    'label': '只用真实标签训练学生（不蒸馏，用来对照）',
    'hard': '用老师的预测标签当目标（老师案例 hard_label_distillation 的做法）',
    'soft': 'alpha * 老师的软标签 KL 散度 + (1 - alpha) * 真实标签交叉熵',
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def teacher_logits(model, encoded, device, batch_size):
    """
    老师在训练集上的 logits 只算一次，后面每个 epoch 直接查表，不用重复跑 BERT
    """
    model.eval()
    outputs = []
    for start in range(0, encoded['input_ids'].size(0), batch_size):
        ids = encoded['input_ids'][start:start + batch_size].to(device)
        mask = encoded['attention_mask'][start:start + batch_size].to(device)
        outputs.append(model(input_ids=ids, attention_mask=mask).logits.float().cpu())
    return torch.cat(outputs)


def distill_loss(student_logits, labels, teacher, mode, conf):
    if mode == 'label':
        return F.cross_entropy(student_logits, labels)
    if mode == 'hard':
        return F.cross_entropy(student_logits, teacher.argmax(dim=-1))
    T = conf.temperature
    soft = F.kl_div(
        F.log_softmax(student_logits / T, dim=-1),
        F.log_softmax(teacher / T, dim=-1),
        log_target=True,
        reduction='batchmean',
    ) * T * T  # 乘 T² 让软标签梯度的量级和温度无关
    hard = F.cross_entropy(student_logits, labels)
    return conf.alpha * soft + (1 - conf.alpha) * hard


def main():
    conf = Config()
    parser = argparse.ArgumentParser(description='Distill a fine-tuned BERT into a BiLSTM student')
    parser.add_argument('--run', default=None, help='teacher run under 04-bert/models; default is best_run.txt')
    parser.add_argument('--mode', choices=sorted(MODES), default='soft')
    parser.add_argument('--epochs', type=int, default=conf.epochs)
    args = parser.parse_args()
    try:
        train_path, val_path = require_splits('train', 'val')
        path = run_dir(args.run)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    set_seed(conf.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    labels = run_labels(path)
    label_to_id = {label: index for index, label in enumerate(labels)}
    settings = run_settings(path)
    teacher, tokenizer = load_run(path, device)
    train, val = load_split(train_path), load_split(val_path)
    encoded = encode_texts(tokenizer, train['text'], **settings)
    targets = torch.tensor([label_to_id[label] for label in train['label']], dtype=torch.long)
    print(f'Mode {args.mode}: {MODES[args.mode]}')
    print(f'Teacher {path.name} on {device}; computing its logits on {len(train)} train rows...')
    logits = teacher_logits(teacher, encoded, device, conf.eval_batch_size)

    teacher_embeddings = teacher.get_input_embeddings().weight.data
    embed_size = teacher_embeddings.size(1) if conf.init_from_teacher else 256
    student = BiLSTMClassifier(
        vocab_size=teacher_embeddings.size(0),
        embed_size=embed_size,
        hidden_size=conf.hidden_size,
        num_layers=conf.num_layers,
        num_classes=len(labels),
        dropout=conf.dropout,
        pad_id=tokenizer.pad_token_id,
    )
    if conf.init_from_teacher:
        student.embedding.weight.data.copy_(teacher_embeddings.cpu())
    del teacher, teacher_embeddings
    student.to(device)
    spec = {
        'teacher_run': path.name, 'mode': args.mode, 'labels': labels,
        'vocab_size': student.embedding.num_embeddings, 'embed_size': embed_size,
        'hidden_size': conf.hidden_size, 'num_layers': conf.num_layers, 'dropout': conf.dropout,
        'pad_id': tokenizer.pad_token_id, **settings,
    }

    loader = DataLoader(
        TensorDataset(encoded['input_ids'], encoded['attention_mask'], targets, logits),
        batch_size=conf.batch_size,
        shuffle=True,
    )
    optimizer = torch.optim.AdamW(student.parameters(), lr=conf.lr)
    output = conf.model_dir / f'bilstm-{args.mode}'
    best, stale, history = {'macro_f1': -1.0}, 0, []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        student.train()
        total = 0.0
        for ids, mask, label_ids, teacher_batch in loader:
            ids, mask = ids.to(device), mask.to(device)
            label_ids, teacher_batch = label_ids.to(device), teacher_batch.to(device)
            loss = distill_loss(student(ids, mask), label_ids, teacher_batch, args.mode, conf)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            optimizer.step()
            total += loss.item()
        probs = student_proba(student, tokenizer, val['text'], spec, device, conf.eval_batch_size)
        metrics = metrics_from_probs(val['label'], probs, labels)
        history.append({'epoch': epoch, 'loss': total / len(loader), 'val_macro_f1': metrics['macro_f1']})
        print(f"Epoch {epoch}/{args.epochs}: loss {total / len(loader):.4f}, "
              f"val Macro-F1 {metrics['macro_f1']:.4f}, {time.time() - start:.0f}s")
        if metrics['macro_f1'] > best['macro_f1']:
            best, stale = metrics, 0
            best['best_epoch'] = epoch
            save_student(output, student, tokenizer, spec)
        else:
            stale += 1
            if stale >= conf.patience:
                print(f'Stopped after epoch {epoch}.')
                break
    best['history'] = history
    write_json(output / 'val_metrics.json', best)
    print_metrics(best, heading=f"Validation BiLSTM ({args.mode}, best epoch {best['best_epoch']})")
    print(f'\nSaved student to {output}. Compare all models with `python benchmark.py`.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
