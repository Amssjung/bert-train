import torch


def encode_texts(tokenizer, texts, max_length, truncation='head', head_ratio=0.5):
    """
    把一批文本编码成 input_ids / attention_mask
    truncation='head'：超长时只留开头，和原来的做法一样
    truncation='head_tail'：超长时留开头 head_ratio 的部分加结尾剩下的部分，
    长文本的风格信号不只在开头，结尾的落款、语气、促销语也有用
    """
    texts = [str(text) for text in texts]
    if truncation == 'head':
        return tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt',
        )
    if truncation != 'head_tail':
        raise ValueError(f'Unknown truncation: {truncation}')
    # 手动拼 [CLS] ... [SEP] 再补齐，不依赖 transformers 4/5 之间变化过的 tokenizer 辅助方法
    budget = max_length - 2
    head = int(budget * head_ratio)
    tail = budget - head
    sequences = []
    for ids in tokenizer(texts, add_special_tokens=False)['input_ids']:
        if len(ids) > budget:
            ids = ids[:head] + (ids[-tail:] if tail > 0 else [])
        sequences.append([tokenizer.cls_token_id, *ids, tokenizer.sep_token_id])
    width = max(len(sequence) for sequence in sequences)
    input_ids = torch.full((len(sequences), width), tokenizer.pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, :len(sequence)] = 1
    return {'input_ids': input_ids, 'attention_mask': attention_mask}
