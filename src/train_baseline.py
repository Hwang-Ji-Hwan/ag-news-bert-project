import json
from pathlib import Path
from time import perf_counter

from data import load_experiment_data
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline


data = load_experiment_data()
train_data = data["train_subset"]
validation_data = data["validation"]

X_train = train_data["text"]
y_train = train_data["label"]
X_validation = validation_data["text"]
y_validation = validation_data["label"]

# 학습용 20,000건으로 TF‑IDF와 로지스틱 회귀를 학습
# 검증용 4,000건의 Macro‑F1과 정확도를 계산
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )),
])

# 시간 확인
start_time = perf_counter()
model.fit(X_train, y_train)
training_time = perf_counter() - start_time

# 검증 데이터로 평가
predictions = model.predict(X_validation)

# 평가지표 : Macro-F1과 정확도 계산
metrics = {
    "model": "TF-IDF + Logistic Regression",
    "train_examples": len(train_data),
    "validation_examples": len(validation_data),
    "macro_f1": f1_score(y_validation, predictions, average="macro"),
    "accuracy": accuracy_score(y_validation, predictions),
    "training_time_seconds": training_time,
    "tfidf": "TfidfVectorizer default settings",
    "logistic_regression": {
        "C": 1.0,
        "solver": "lbfgs",
        "max_iter": 1000,
        "random_state": 42,
    },
}

Path("checkpoints").mkdir(parents=True, exist_ok=True)
Path("results").mkdir(parents=True, exist_ok=True)

dump(model, "checkpoints/baseline_tfidf_logreg.joblib")
Path("results/baseline_metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"학습 데이터: {len(train_data)}건")
print(f"검증 데이터: {len(validation_data)}건")
print(f"Macro-F1: {metrics['macro_f1']:.4f}")
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"학습 시간: {training_time:.2f}초")
print("모델 저장: checkpoints/baseline_tfidf_logreg.joblib")
print("결과 저장: results/baseline_metrics.json")