"""
Ex. No: 10 - Fine-Tuning a Pre-Trained Language Model for a
Domain-Specific Application

Fine-tunes distilbert-base-uncased on a subset of the IMDB movie-review
dataset for binary sentiment classification, demonstrating transfer
learning: adapting a general-purpose pre-trained encoder to a specific
downstream task/domain by continuing training on a smaller labelled
dataset.
"""

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score

MODEL_NAME = "distilbert-base-uncased"


def main():
    # 1. Load a domain-specific dataset (IMDB movie reviews)
    dataset = load_dataset("stanfordnlp/imdb")
    small_train = dataset["train"].shuffle(seed=42).select(range(2000))
    small_test = dataset["test"].shuffle(seed=42).select(range(500))

    # 2. Tokenize
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)

    train_ds = small_train.map(tokenize, batched=True)
    test_ds = small_test.map(tokenize, batched=True)

    # 3. Load pre-trained model with a classification head
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    # 4. Training arguments
    args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy="epoch",
        logging_steps=50,
        report_to=[],
    )

    def compute_metrics(pred):
        preds = np.argmax(pred.predictions, axis=1)
        return {"accuracy": accuracy_score(pred.label_ids, preds)}

    # 5. Train
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # 6. Evaluate and save
    metrics = trainer.evaluate()
    print("Evaluation metrics:", metrics)
    model.save_pretrained("./fine_tuned_distilbert_imdb")
    tokenizer.save_pretrained("./fine_tuned_distilbert_imdb")


if __name__ == "__main__":
    main()
