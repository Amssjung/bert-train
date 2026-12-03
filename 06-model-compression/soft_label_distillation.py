import time
import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
from bert_classifier import BertClassifier
from bilstm_classifier import BiLSTMClassifier
from config import Config
from hard_label_distillation import model2dev
from utils import build_dataloader, get_time_diff

warnings.filterwarnings('ignore')
conf = Config()


def model2train():
    T = 2.0
    alphe = 0.7
    step = 0
    best_dev_f1 = 0.0
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    teacher_model = BertClassifier().to(conf.device)
    teacher_model.load_state_dict(torch.load(conf.model_save_path, map_location=conf.device))
    student_model = BiLSTMClassifier().to(conf.device)
    optimizer = AdamW(student_model.parameters(), lr=conf.learning_rate)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(conf.num_epochs):
        student_model.train()
        teacher_model.eval()
        pbar = tqdm(train_dataloader, desc=f'Epoch {epoch + 1}/{conf.num_epochs}')
        for batch_idx, batch in enumerate(pbar):
            batch = [i.to(conf.device) for i in batch]
            input_ids, attention_mask, labels = batch
            with torch.no_grad():
                teacher_logits = teacher_model(input_ids, attention_mask)
                teacher_preds = torch.argmax(teacher_logits, dim=-1)
            student_logtis = student_model(input_ids, attention_mask)
            teacher_log_probs = F.log_softmax(teacher_logits / T, dim=-1)
            student_log_probs = F.log_softmax(student_logtis / T, dim=-1)
            soft_loss = F.kl_div(
                student_log_probs,
                teacher_log_probs,
                log_target=True,
                reduction='batchmean'
            ) * T * T
            hard_loss = criterion(student_logtis, teacher_preds)
            loss = alphe * soft_loss + (1 - alphe) * hard_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            step += 1
            pbar.set_postfix(
                {
                    'Step': step,
                    'Loss': f'{loss.item():.4f}'
                }
            )
        report, f1score, accuracy, precision = model2dev(student_model, dev_dataloader, conf.device)
        pbar.set_postfix(
            {
                'Step': step,
                'Dev_F1': f'{f1score:.4f}',
                'Dev_Acc': f'{accuracy:.4f}',
                'Dev_Precision': f'{precision:.4f}',
            }
        )
        print(f'\nEpoch {epoch + 1}/{conf.num_epochs}')
        print(f'report: {report}')
        if f1score > best_dev_f1:
            best_dev_f1 = f1score
            torch.save(student_model.state_dict(), conf.distill_s_model_save_path)


if __name__ == '__main__':
    start_time = time.time()
    model2train()
    total_training_duration = get_time_diff(start_time)
    print(f'Total training duration: {total_training_duration}')
