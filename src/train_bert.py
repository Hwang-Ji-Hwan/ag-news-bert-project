import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_experiment_data


# 이번 실행은 길이 32 조건이다. 다음 실행 때 64, 128로 바꾼다.
MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
SEED = 42
TOKENIZE_BATCH_SIZE = 256


# Python, NumPy, PyTorch의 난수 시드를 맞춘다.
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)

print(f"사용 장치: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# 기존 프로젝트와 같은 데이터 분할을 불러온다.
data = load_experiment_data()
train_data = data["train_subset"]
validation_data = data["validation"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def measure_token_lengths(dataset):
    """절단하기 전 토큰 수를 계산한다. 특수 토큰도 포함한다."""
    lengths = []
    texts = dataset["text"]

    for start in range(0, len(texts), TOKENIZE_BATCH_SIZE):
        text_batch = texts[start : start + TOKENIZE_BATCH_SIZE]

        # truncation=False로 원래 길이를 확인한다.
        encoded = tokenizer(
            text_batch,
            truncation=False,
            padding=False,
            add_special_tokens=True,
        )
        lengths.extend(len(token_ids) for token_ids in encoded["input_ids"])

    return np.asarray(lengths)


# 학습·검증 데이터에서 각 길이별 잘림 정도를 기록한다.
train_lengths = measure_token_lengths(train_data)
validation_lengths = measure_token_lengths(validation_data)

length_stats = {
    "tokenizer": MODEL_NAME,
    "special_tokens_included": True,
    "train": {},
    "validation": {},
}

for split_name, lengths in [
    ("train", train_lengths),
    ("validation", validation_lengths),
]:
    length_stats[split_name] = {
        "examples": int(len(lengths)),
        "mean_tokens": round(float(np.mean(lengths)), 2),
        "median_tokens": round(float(np.median(lengths)), 2),
        "max_tokens": int(np.max(lengths)),
        "truncation": {},
    }

    for limit in [32, 64, 128]:
        truncated_count = int(np.sum(lengths > limit))
        length_stats[split_name]["truncation"][str(limit)] = {
            "count": truncated_count,
            "percent": round(100 * truncated_count / len(lengths), 2),
        }

Path("results").mkdir(parents=True, exist_ok=True)
Path("results/token_length_stats.json").write_text(
    json.dumps(length_stats, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("길이 32에서 잘리는 학습 데이터 비율:",
      f"{length_stats['train']['truncation']['32']['percent']}%")
print("길이 32에서 잘리는 검증 데이터 비율:",
      f"{length_stats['validation']['truncation']['32']['percent']}%")


def tokenize_batch(batch):
    # 이 실행 조건인 길이 32에 맞춰 패딩하고 긴 입력은 자른다.
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


def prepare_dataset(dataset):
    # 텍스트를 토큰 ID로 바꾸고 모델 입력 형식으로 맞춘다.
    tokenized = dataset.map(tokenize_batch, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
    )
    return tokenized


train_tokens = prepare_dataset(train_data)
validation_tokens = prepare_dataset(validation_data)

# 학습 배치만 무작위로 섞고, 검증 데이터 순서는 유지한다.
generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_tokens,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator,
)
validation_loader = DataLoader(
    validation_tokens,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# 네 개의 AG News 클래스를 출력하는 분류 모델을 불러온다.
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=4,
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


def evaluate():
    """검증 데이터의 Macro-F1과 정확도를 계산한다."""
    model.eval()
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for batch in validation_loader:
            labels = batch["labels"]
            inputs = {
                name: tensor.to(device)
                for name, tensor in batch.items()
                if name != "labels"
            }

            logits = model(**inputs).logits
            predictions = logits.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    macro_f1 = f1_score(all_labels, all_predictions, average="macro")
    accuracy = accuracy_score(all_labels, all_predictions)
    return macro_f1, accuracy


history = []
best_macro_f1 = -1.0
best_epoch = None
best_accuracy = None
best_epoch_time = None

checkpoint_dir = Path(
    f"checkpoints/bert_len{MAX_LENGTH}_seed{SEED}"
)
checkpoint_dir.mkdir(parents=True, exist_ok=True)

# 학습 루프의 GPU 메모리 최고치를 측정하도록 초기화한다.
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)

for epoch in range(1, EPOCHS + 1):
    model.train()
    loss_sum = 0.0

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    epoch_start = perf_counter()

    for step, batch in enumerate(train_loader, start=1):
        batch = {
            name: tensor.to(device)
            for name, tensor in batch.items()
        }

        optimizer.zero_grad(set_to_none=True)
        outputs = model(**batch)  # logits는 [배치 크기, 4] 모양이다.
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * batch["labels"].size(0)

        if epoch == 1 and step == 1:
            print(f"첫 배치 input_ids 모양: {batch['input_ids'].shape}")
            print(f"첫 배치 logits 모양: {outputs.logits.shape}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    epoch_time = perf_counter() - epoch_start
    average_loss = loss_sum / len(train_tokens)
    macro_f1, accuracy = evaluate()

    epoch_result = {
        "epoch": epoch,
        "train_loss": average_loss,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
        "training_time_seconds": epoch_time,
    }
    history.append(epoch_result)

    print(
        f"에폭 {epoch}/{EPOCHS} | "
        f"loss={average_loss:.4f} | "
        f"Macro-F1={macro_f1:.4f} | "
        f"Accuracy={accuracy:.4f} | "
        f"학습 시간={epoch_time:.2f}초"
    )

    # 검증 Macro-F1이 가장 높은 에폭의 모델을 저장한다.
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_accuracy = accuracy
        best_epoch = epoch
        best_epoch_time = epoch_time
        model.save_pretrained(checkpoint_dir)
        tokenizer.save_pretrained(checkpoint_dir)


peak_memory_gb = None
if device.type == "cuda":
    peak_memory_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

results = {
    "model": MODEL_NAME,
    "max_sequence_length": MAX_LENGTH,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "optimizer": "AdamW",
    "weight_decay": WEIGHT_DECAY,
    "seed": SEED,
    "train_examples": len(train_tokens),
    "validation_examples": len(validation_tokens),
    "best_epoch": best_epoch,
    "best_macro_f1": best_macro_f1,
    "best_accuracy": best_accuracy,
    "best_epoch_training_time_seconds": best_epoch_time,
    "peak_gpu_memory_gb": peak_memory_gb,
    "history": history,
}

result_path = Path(f"results/bert_len{MAX_LENGTH}_seed{SEED}.json")
result_path.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print(f"최고 검증 Macro-F1 에폭: {best_epoch}")
print(f"저장된 모델: {checkpoint_dir}")
print(f"저장된 결과: {result_path}")
print(f"최대 GPU 메모리: {peak_memory_gb:.2f}GB")