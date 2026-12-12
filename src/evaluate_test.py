import json
from pathlib import Path

import pandas as pd
import torch
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_experiment_data


BATCH_SIZE = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 기존 분할을 불러오고 공식 테스트 split만 평가에 사용한다.
data = load_experiment_data()
test_data = data["test"]
texts = test_data["text"]
labels = test_data["label"]
label_names = test_data.features["label"].names
label_ids = list(range(len(label_names)))


def calculate_metrics(true_labels, predictions):
    """Accuracy, Macro-F1, 클래스별 지표, 혼동행렬을 계산한다."""
    return {
        "accuracy": accuracy_score(true_labels, predictions),
        "macro_f1": f1_score(
            true_labels, predictions, average="macro"
        ),
        "class_report": classification_report(
            true_labels,
            predictions,
            labels=label_ids,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            true_labels,
            predictions,
            labels=label_ids,
        ).tolist(),
    }


def predict_bert(checkpoint_path, max_length):
    """저장된 BERT 체크포인트로 테스트 문서의 라벨을 예측한다."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_path
    ).to(device)
    model.eval()

    def tokenize_batch(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = test_data.map(tokenize_batch, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
    )

    loader = DataLoader(
        tokenized,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    predictions = []

    # 평가 중에는 가중치를 업데이트하지 않는다.
    with torch.no_grad():
        for batch in loader:
            inputs = {
                name: tensor.to(device)
                for name, tensor in batch.items()
                if name != "labels"
            }
            logits = model(**inputs).logits
            predictions.extend(logits.argmax(dim=1).cpu().tolist())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return predictions


# TF-IDF 기준 모델을 불러와 테스트 데이터를 예측한다.
baseline_model = load(
    "checkpoints/baseline_tfidf_logreg.joblib"
)
predictions_by_model = {
    "tfidf_logreg": baseline_model.predict(texts).tolist()
}

# 최대 길이별로 저장한 BERT 체크포인트를 각각 평가한다.
for max_length in [32, 64, 128]:
    checkpoint = f"checkpoints/bert_len{max_length}_seed42"
    model_name = f"bert_len{max_length}"
    predictions_by_model[model_name] = predict_bert(
        checkpoint,
        max_length,
    )

# 모델별 최종 지표를 기록한다.
metrics_by_model = {
    model_name: calculate_metrics(labels, predictions)
    for model_name, predictions in predictions_by_model.items()
}

Path("results").mkdir(parents=True, exist_ok=True)

Path("results/test_metrics.json").write_text(
    json.dumps(metrics_by_model, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# 나중에 오분류 사례와 모델 간 예측 차이를 확인할 수 있게 저장한다.
prediction_table = pd.DataFrame({
    "example_id": range(len(test_data)),
    "text": texts,
    "true_label": [label_names[label] for label in labels],
})

for model_name, predictions in predictions_by_model.items():
    prediction_table[model_name] = [
        label_names[label] for label in predictions
    ]

prediction_table.to_csv(
    "results/test_predictions.csv",
    index=False,
    encoding="utf-8",
)

for model_name, metrics in metrics_by_model.items():
    print(
        f"{model_name}: "
        f"Macro-F1={metrics['macro_f1']:.4f}, "
        f"Accuracy={metrics['accuracy']:.4f}"
    )

print("지표 저장: results/test_metrics.json")
print("예측 저장: results/test_predictions.csv")