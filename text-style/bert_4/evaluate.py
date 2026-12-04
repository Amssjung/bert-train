import json
import sys
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from baseline_2.linear import load_split, metrics_from_predictions, print_metrics
from bert import make_loader, predict_frame, resolve_model_dir
from config import Config


def saved_label_maps(model):
    id_to_label = {int(index): label for index, label in model.config.id2label.items()}
    label_to_id = {label: index for index, label in id_to_label.items()}
    labels = [id_to_label[index] for index in sorted(id_to_label)]
    return label_to_id, id_to_label, labels


def score_model(model, tokenizer, frame, conf, device, label_to_id, id_to_label, labels):
    model.to(device)
    loader = make_loader(frame, label_to_id, tokenizer, conf, shuffle=False)
    y_true, y_pred = predict_frame(model, loader, id_to_label, device)
    return metrics_from_predictions(y_true, y_pred, labels)


def main() -> int:
    conf = Config()
    test_path = conf.processed_dir / "test.csv"
    if not test_path.exists():
        print(f"Missing {test_path}. Run python prepare.py first.", file=sys.stderr)
        return 1
    model_dir = resolve_model_dir(conf.bert_output_path)
    if model_dir is None:
        print(f"Saved MacBERT not found at {conf.bert_output_path}", file=sys.stderr)
        print("Run python bert_baseline.py before scoring the test split.", file=sys.stderr)
        return 1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {model_dir}")
    print(f"Device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    label_to_id, id_to_label, labels = saved_label_maps(model)
    test = load_split(test_path)
    metrics = score_model(
        model,
        tokenizer,
        test,
        conf,
        device,
        label_to_id,
        id_to_label,
        labels,
    )
    metrics_path = conf.bert_metrics_path.with_name("macbert_test_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print_metrics(metrics, heading="Test MacBERT")
    if conf.bert_metrics_path.exists():
        validation = json.loads(conf.bert_metrics_path.read_text(encoding="utf-8"))
        print(f"\nValidation Macro-F1: {validation['macro_f1']:.4f}")
        print(f"Test Macro-F1:       {metrics['macro_f1']:.4f}")
    print(f"\nSaved metrics to {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
