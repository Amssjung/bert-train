import argparse
import shutil
import sys
import time

import torch
from transformers import get_linear_schedule_with_warmup

from config import Config
from bert_classifier import FGM, build_model
from utils import class_weights, label_maps, make_loader, set_seed
from common.bert_runtime import predict_proba
from common.io import load_split, read_labels, require_splits, save_probs, write_json
from common.metrics import metrics_from_probs, print_metrics

TUNABLE = (
    'model_path', 'max_length', 'truncation', 'head_ratio', 'epochs', 'patience',
    'batch_size', 'eval_batch_size', 'lr', 'weight_decay', 'warmup_ratio',
    'max_grad_norm', 'label_smoothing', 'fgm_epsilon', 'seed',
)


def parse_args(conf):
    """
    命令行参数覆盖 config.py 的默认值，方便同一份代码跑不同实验
    """
    parser = argparse.ArgumentParser(description='Fine-tune a Chinese BERT for text style classification')
    parser.add_argument('--name', default='base', help='experiment name; the run is saved as models/<name>-s<seed>')
    for key in TUNABLE:
        value = getattr(conf, key)
        kind = type(value) if value is not None else str
        parser.add_argument(f"--{key.replace('_', '-')}", type=kind, default=value)
    parser.add_argument('--no-class-weights', action='store_true')
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--limit', type=int, default=0, help='use only the first N train/val rows (smoke tests)')
    args = parser.parse_args()
    for key in TUNABLE:
        setattr(conf, key, getattr(args, key))
    conf.class_weights = conf.class_weights and not args.no_class_weights
    conf.amp = conf.amp and not args.no_amp
    if conf.truncation not in ('head', 'head_tail'):
        parser.error('--truncation must be head or head_tail')
    return args


def evaluate_probs(model, tokenizer, frame, conf, device):
    """
    概率计算
    """
    settings = {'max_length': conf.max_length, 'truncation': conf.truncation, 'head_ratio': conf.head_ratio}
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=conf.amp and device.type == 'cuda'):
        return predict_proba(model, tokenizer, frame['text'], settings, device, batch_size=conf.eval_batch_size)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, fgm, conf, device):
    """
    一轮训练：前向、反传；开了 FGM 就在扰动后的词向量上再前向反传一次；
    梯度裁剪后更新参数，学习率调度器每一步更新一次
    """
    model.train()
    use_amp = conf.amp and device.type == 'cuda'
    total_loss = 0.0
    for batch in loader:
        labels = batch.pop('labels').to(device)
        batch = {name: value.to(device) for name, value in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch).logits
        loss = criterion(logits.float(), labels)
        scaler.scale(loss).backward()  # 有关AMP，写法有些许差别而已，流程不变
        if fgm is not None:
            fgm.attack()  # 有对抗的话在对抗上也作一次传播
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                adv_logits = model(**batch).logits
            scaler.scale(criterion(adv_logits.float(), labels)).backward()
            fgm.restore()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), conf.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()  # 跟梯度相关，看梯度是否超出限制，没超过就step，超过就只更新优化器
        scheduler.step()  # 参数更新完了之后调学习率
        optimizer.zero_grad(set_to_none=True)
        total_loss += loss.item()
    return total_loss / max(1, len(loader))


def fine_tune(model, tokenizer, train, val, labels, conf, device):
    label_to_id, _ = label_maps(labels)
    model.to(device)
    loader = make_loader(train, label_to_id, tokenizer, conf, shuffle=True)
    weights = class_weights(train, labels).to(device) if conf.class_weights else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=conf.label_smoothing)
    no_decay = ('bias', 'LayerNorm.weight', 'layer_norm.weight')
    # 这里表示这些参数不做权重衰减，基本上是Bert的层归一化
    groups = [
        {'params': [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         'weight_decay': conf.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         'weight_decay': 0.0},
    ]  # 找到上述定义的无衰减参数
    optimizer = torch.optim.AdamW(groups, lr=conf.lr)
    total_steps = max(1, conf.epochs * len(loader))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * conf.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler('cuda', enabled=conf.amp and device.type == 'cuda')
    fgm = FGM(model, epsilon=conf.fgm_epsilon) if conf.fgm_epsilon > 0 else None
    # 下面初始化指标，训练算损失，概率，打分，保存，找最佳模型...
    best = {'macro_f1': -1.0}
    best_state, best_probs = None, None
    history, stale = [], 0
    for epoch in range(1, conf.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, fgm, conf, device)
        probs = evaluate_probs(model, tokenizer, val, conf, device)
        metrics = metrics_from_probs(val['label'], probs, labels)
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_macro_f1': metrics['macro_f1'],
                        'lr': scheduler.get_last_lr()[0], 'seconds': time.time() - start})
        print(f"Epoch {epoch}/{conf.epochs}: train loss {train_loss:.4f}, "
              f"val Macro-F1 {metrics['macro_f1']:.4f}, {time.time() - start:.0f}s")
        if metrics['macro_f1'] > best['macro_f1']:
            best = metrics
            best['best_epoch'] = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            best_probs = probs
            stale = 0
        else:
            stale += 1
            if stale >= conf.patience:
                print(f"Stopped after epoch {epoch}. Best val Macro-F1 {best['macro_f1']:.4f} at epoch {best['best_epoch']}")
                break
    model.load_state_dict(best_state)
    best['history'] = history
    return best, best_probs


def main():
    conf = Config()
    args = parse_args(conf)
    try:
        train_path, val_path = require_splits('train', 'val')
        labels = read_labels()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    train = load_split(train_path)
    val = load_split(val_path)
    if args.limit:
        train, val = train.head(args.limit), val.head(args.limit)
    set_seed(conf.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        model, tokenizer, model_dir = build_model(conf, labels)
    except (OSError, FileNotFoundError) as error:
        print(f'Could not load {conf.model_path}: {error}', file=sys.stderr)
        print('Set model_path in config.py or pass --model-path (a local folder or e.g. hfl/chinese-macbert-base).',
              file=sys.stderr)
        return 1
    run_name = f'{args.name}-s{conf.seed}'
    output = conf.runs_dir / run_name
    print(f'Run {run_name}: {model_dir} on {device}, train {len(train)}, val {len(val)}')
    metrics, probs = fine_tune(model, tokenizer, train, val, labels, conf, device)
    if output.exists():
        shutil.rmtree(output)  # 同名重训时删掉旧的 test_metrics.json 等，否则 summarize.py 会显示旧分数
    output.mkdir(parents=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    settings = {key: getattr(conf, key) for key in TUNABLE}
    settings.update(name=args.name, run=run_name, class_weights=conf.class_weights, amp=conf.amp,
                    resolved_model=str(model_dir), labels=list(labels))
    write_json(output / 'train_args.json', settings)
    write_json(output / 'val_metrics.json', metrics)
    save_probs(output / 'val_probs.npy', probs)
    print_metrics(metrics, heading=f'Validation {run_name} (best epoch {metrics["best_epoch"]})')
    print(f'\nSaved run to {output}')
    print('test.csv was not used. Compare runs with `python summarize.py`.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
