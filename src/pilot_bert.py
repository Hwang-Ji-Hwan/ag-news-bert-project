from time import perf_counter

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import load_experiment_data

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 8
PILOT_TRAIN_SIZE = 512
PILOT_VALIDATION_SIZE = 256
LEARNING_RATE = 2e-5
SEED = 42

# 같은 조건으로 다시 실행할 수 있도록 시드를 고정한다.
torch.manual_seed(SEED)

# GPU를 사용할 수 있으면 GPU, 아니면 CPU를 선택한다.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 장치: {device}")

if device.type == "cuda":
    torch.cuda.manual_seed_all(SEED)
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# 프로젝트에서 정한 학습·검증 분할을 불러온다.
data = load_experiment_data()
train_data = data["train_subset"]
validation_data = data["validation"]


# 각 클래스가 균형 있게 들어가도록 파일럿용 데이터를 뽑는다.
pilot_train = train_data.train_test_split(
    train_size=PILOT_TRAIN_SIZE,
    stratify_by_column="label",
    seed=SEED,
)["train"]

pilot_validation = validation_data.train_test_split(
    train_size=PILOT_VALIDATION_SIZE,
    stratify_by_column="label",
    seed=SEED,
)["train"]


# BERT 모델과 짝이 맞는 토크나이저를 불러온다.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_batch(batch):
    # 모든 입력을 길이 128로 맞춰 메모리 사용량을 확인한다.
    return tokenizer(
        batch["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


def prepare_for_model(dataset):
    # 뉴스 텍스트를 토큰 ID와 attention mask로 바꾼다.
    tokenized = dataset.map(tokenize_batch, batched=True)

    # 모델이 정답 라벨을 labels라는 이름으로 받게 한다.
    tokenized = tokenized.rename_column("label", "labels")

    # 학습에 필요한 열을 PyTorch 텐서로 읽는다.
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "token_type_ids", "labels"],
    )
    return tokenized


train_tokens = prepare_for_model(pilot_train)
validation_tokens = prepare_for_model(pilot_validation)

# 한 번에 8개 기사를 모델에 넣는다.
train_loader = DataLoader(train_tokens, batch_size=BATCH_SIZE, shuffle=True)
validation_loader = DataLoader(
    validation_tokens,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# 입력 텐서 shape: [기사 수, 토큰 수]
first_batch = next(iter(train_loader))
print(f"input_ids shape: {first_batch['input_ids'].shape}")
print(f"labels shape: {first_batch['labels'].shape}")


# AG News의 네 클래스를 예측하도록 분류 모델을 준비한다.
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=4,
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)


# 학습 시간과 GPU 메모리는 학습 루프만 대상으로 잰다.
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)

start_time = perf_counter()
model.train()
loss_sum = 0.0

for batch in train_loader:
    # 배치의 텐서들을 GPU 또는 CPU로 옮긴다.
    batch = {name: tensor.to(device) for name, tensor in batch.items()}

    optimizer.zero_grad(set_to_none=True)
    outputs = model(**batch)  # logits shape: [배치 크기, 클래스 수]
    loss = outputs.loss
    loss.backward()
    optimizer.step()

    loss_sum += loss.item() * batch["labels"].size(0)

if device.type == "cuda":
    torch.cuda.synchronize(device)

training_time = perf_counter() - start_time
average_loss = loss_sum / len(train_tokens)


# 검증 데이터로 예측하되, 가중치는 업데이트하지 않는다.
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

        outputs = model(**inputs)
        predictions = outputs.logits.argmax(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())


macro_f1 = f1_score(all_labels, all_predictions, average="macro")
accuracy = accuracy_score(all_labels, all_predictions)

print(f"파일럿 학습 데이터: {len(train_tokens)}건")
print(f"파일럿 검증 데이터: {len(validation_tokens)}건")
print(f"평균 학습 loss: {average_loss:.4f}")
print(f"파일럿 검증 Macro-F1: {macro_f1:.4f}")
print(f"파일럿 검증 Accuracy: {accuracy:.4f}")
print(f"학습 시간: {training_time:.2f}초")

if device.type == "cuda":
    peak_memory_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    print(f"최대 GPU 메모리 사용량: {peak_memory_gb:.2f}GB")

print("파일럿 완료: 공식 테스트 데이터는 사용하지 않았습니다.")