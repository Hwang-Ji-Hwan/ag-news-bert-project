from datasets import load_dataset


def load_experiment_data(
    train_size=20_000,
    validation_size=4_000,
    seed=42,
):
    raw_dataset = load_dataset("fancyzhx/ag_news")

    train_validation = raw_dataset["train"].train_test_split(
        test_size=validation_size,
        stratify_by_column="label",
        seed=seed,
    )

    full_train_data = train_validation["train"]
    validation_data = train_validation["test"]

    train_subset = full_train_data.train_test_split(
        train_size=train_size,
        stratify_by_column="label",
        seed=seed,
    )["train"]

    return {
        "raw_dataset": raw_dataset,
        "full_train": full_train_data,
        "train_subset": train_subset,
        "validation": validation_data,
        "test": raw_dataset["test"],
    }