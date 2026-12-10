import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.bert_runtime import resolve_model_dir


def build_model(conf, labels):
    """
    预训练模型 + 分类头，标签映射写进 config，保存后 evaluate/压缩/前端都能直接读到
    """
    model_dir = resolve_model_dir(conf.model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=len(labels),
        id2label={index: label for index, label in enumerate(labels)},
        label2id={label: index for index, label in enumerate(labels)},
    )
    return model, tokenizer, model_dir


class FGM:
    """
    对抗训练：沿梯度方向给词向量加一个小扰动 epsilon * g / ||g||，
    在扰动后的输入上再算一次损失并反传，让模型对输入的微小变化不敏感
    """

    def __init__(self, model, epsilon=1.0, target='word_embeddings'):
        self.model = model
        self.epsilon = epsilon
        self.target = target
        self.backup = {}

    def attack(self):
        """
        推一次梯度
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.target in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and torch.isfinite(norm):
                    param.data.add_(self.epsilon * param.grad / norm)

    def restore(self):
        """
        如果有就恢复，没有就什么都不做，因为前面有对抗，
        我们要保证优化做step之前对的数据是原始数据，不是对抗后的数据
        """
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}
