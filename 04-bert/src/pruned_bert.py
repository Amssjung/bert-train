import torch
import torch.nn.utils.prune as prune
from bert_classifier import BertClassifier
from config import Config
from train import model2train
from utils import build_dataloader

conf = Config()


def compute_sparsity(model):
    total_params = 0
    zero__params = 0
    for i in range(12):
        weight = model.bert.encoder.layer[i].attention.self.query.weight
        total_params += weight.numel()
        zero__params += (weight == 0).sum().item()
    return zero__params / total_params if total_params > 0 else 0


def print_weight(weight, name, rows=5, cols=5):
    print(f'\n{name} first {rows}x{cols}:')
    print(weight[:rows, :cols])


def main():
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    model = BertClassifier().to(conf.device)
    model.load_state_dict(torch.load(conf.model_save_path))
    print('before pruning')
    print(model.bert.encoder.layer[0].attention.self)
    print_weight(
        model.bert.encoder.layer[0].attention.self.query.weight,
        'layer[0].attention.self.query.weight before pruning'
    )
    params_to_prune = []
    for i in range(12):
        query = model.bert.encoder.layer[i].attention.self.query
        params_to_prune.append((query, 'weight'))
    prune.global_unstructured(
        params_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=0.3
    )
    for module, param in params_to_prune:
        prune.remove(module, param)
    print('\nafter pruning')
    print(model.bert.encoder.layer[0].attention.self)
    print_weight(
        model.bert.encoder.layer[0].attention.self.query.weight,
        'layer[0].attention.self.query.weight after pruning'
    )


if __name__ == '__main__':
    main()
