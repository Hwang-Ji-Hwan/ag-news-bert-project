from collections import Counter
from data import load_experiment_data

data = load_experiment_data()

dataset = data["raw_dataset"]
full_train_data = data["full_train"]
train_data = data["train_subset"]
valid_data = data["validation"]
test_data = data["test"]

label_names = train_data.features['label'].names
print("학습 데이터:", len(train_data))

counts = Counter(train_data['label'])
print("[학습 데이터 라벨 분포]", {
    label_names[label_id]: counts[label_id]
    for label_id in range(len(label_names))
})

# 텍스트 데이터에 빈 값 혹은 중복이 있는지 확인
for split_name in ("train", "test"):
    texts = dataset[split_name]['text']
    valid_texts = [text for text in texts if text is not None]

    empty_count = sum(not text.strip() for text in valid_texts) # 빈 문자열 또는 공백만 있는 텍스트 수
    missing_count = len(texts) - len(valid_texts) # None인 텍스트 
    duplicate_count = len(valid_texts) - len(set(valid_texts))
    average_length = sum(len(text) for text in valid_texts) / len(valid_texts)

    print(f"[{split_name} 텍스트 데이터 통계]")
    print(f"빈 텍스트 수: {empty_count}")
    print(f"결측 텍스트 수: {missing_count}")
    print(f"중복 텍스트 수: {duplicate_count}")
    print(f"평균 텍스트 길이: {average_length:.2f}자")

    