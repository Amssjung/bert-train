import time
import warnings
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_score
from torch.optim import AdamW
from tqdm import tqdm
from bert_classifier import BertClassifier
from bilstm_classifier import BiLSTMClassifier
from config import Config
from utils import build_dataloader, get_time_diff

warnings.filterwarnings('ignore')
conf = Config()


def model2train(teacher_model, student_model, train_loader, dev_loader):
    best_dev_f1 = 0.0
    step = 0
    patience = 3
    epochs_no_improve = 0
    optimizer = AdamW(student_model.parameters(), lr=conf.learning_rate)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(conf.num_epochs):
        student_model.train()
        teacher_model.eval()
        total_loss = 0.0
        train_preds, train_labels = [], []
        epoch_start_time = time.time()
        pbar = tqdm(train_loader, desc=f'Epoch{epoch + 1}/{conf.num_epochs}')
        for batch in pbar:
            step_start_time = time.time()
            batch = [i.to(conf.device) for i in batch]
            input_ids, attention_mask, labels = batch
            with torch.no_grad():
                teacher_logits = teacher_model(input_ids, attention_mask)
                teacher_preds = torch.argmax(teacher_logits, dim=1)
            student_logtis = student_model(input_ids, attention_mask)
            loss = criterion(student_logtis, teacher_preds)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            preds = torch.argmax(student_logtis, dim=1)
            train_preds.extend(preds.cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            step += 1
            step_duration = time.time() - step_start_time
            avg_loss = total_loss / (step if step > 0 else 1)
            pbar.set_postfix(
                {
                    'Step': step,
                    'Loss': f'{avg_loss:.4f}',
                    'Step_Time': f'{step_duration:.2f}s'
                }
            )
        report, f1score, accuracy, precision = model2dev(student_model, dev_loader, conf.device)
        epoch_duration = time.time() - epoch_start_time
        pbar.set_postfix(
            {
                'Step': step,
                'Loss': f'{avg_loss:.4f}',
                'Dev_F1': f'{f1score:.4f}',
                'Dev_Accuracy': f'{accuracy:.4f}',
                'Epoch_Time': f'{epoch_duration:.2f}'
            }
        )
        print(f'Step{step}, Epoch{epoch + 1}/{conf.num_epochs}')
        print(f'Step Duration: {step_duration:.2f}s')
        print(f'Train Loss: {avg_loss:.4f}')
        print(f'Dev F1: {f1score:.4f}, Dev Accuracy: {accuracy:.4f}')
        print(f'Dev Precision: {precision:.4f}')
        print(f'Dev report:\n{report}')
        if f1score > best_dev_f1:
            best_dev_f1 = f1score
            torch.save(student_model.state_dict(), conf.distill_h_model_save_path)
            print('models save')
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f'Dev F1 not improve:{epochs_no_improve}/{patience}')
            if epochs_no_improve >= patience:
                print(f'early stop')
                break
        student_model.train()


def model2dev(model, data_loader, device):
    model.eval()
    preds, true_labels = [], []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='BiLSTM Classifier Evaluating...'):
            batch = [i.to(device) for i in batch]
            input_ids, attention_mask, labels = batch
            logits = model(input_ids, attention_mask)
            batch_preds = torch.argmax(logits, dim=1)
            preds.extend(batch_preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
        report = classification_report(true_labels, preds)
        f1score = f1_score(true_labels, preds, average='micro')
        accuracy = accuracy_score(true_labels, preds)
        precision = precision_score(true_labels, preds, average='micro')
    return report, f1score, accuracy, precision


if __name__ == '__main__':
    start_time = time.time()
    conf = Config()
    train_dataloader, dev_dataloader, test_dataloader = build_dataloader()
    teacher_model = BertClassifier().to(conf.device)
    teacher_model.load_state_dict(torch.load(conf.model_save_path, map_location=conf.device))
    student_model = BiLSTMClassifier().to(conf.device)
    model2train(teacher_model, student_model, train_dataloader, dev_dataloader)
    total_training_duration = get_time_diff(start_time)
    print(f'hard train time: {total_training_duration}')
