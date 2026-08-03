# Ex. No. 10 — Fine-Tuning a Pre-Trained Language Model for a Domain-Specific Application

## Aim
To fine-tune a pre-trained language model (DistilBERT) on a domain-specific labelled dataset for
a text-classification task.

## Objective
To understand the process of transfer learning — adapting a general-purpose pre-trained model to
a specific downstream task and domain by continuing training on a smaller, labelled dataset.

## Software Requirements
- Python 3.9+
- `transformers`, `datasets`, `torch`, `scikit-learn`
- Pre-trained model: `distilbert-base-uncased`
- GPU-enabled environment recommended

## Theory
Fine-tuning adapts a pre-trained foundation model to a specific downstream task by continuing
training on a smaller, task/domain-specific labelled dataset, updating some or all of the model's
weights. This leverages the general linguistic knowledge already captured during pre-training,
requiring far less data and compute than training from scratch. For text classification, a
classification head (a linear layer) is added on top of the pre-trained transformer encoder's
pooled output. During fine-tuning, cross-entropy loss between the predicted class probabilities
and the true labels is minimised using gradient descent (typically with the AdamW optimizer and a
small learning rate) over a few epochs. Fine-tuning is widely used to specialise LLMs for domains
such as medical, legal, or customer-support text classification, sentiment detection, and intent
recognition.

## Algorithm
1. Load a domain-specific labelled dataset (text + label pairs) — IMDB movie reviews.
2. Load the pre-trained tokenizer and tokenize the dataset (padding/truncation).
3. Load the pre-trained model with a classification head matching the number of labels.
4. Define training arguments (learning rate, epochs, batch size).
5. Train the model on the training split using the Hugging Face Trainer API.
6. Evaluate the fine-tuned model on the validation/test split.
7. Save the fine-tuned model for later inference.

## How to Run
```bash
pip install -r requirements.txt
python fine_tune.py
```

Trains on a 2000-sample subset of IMDB for 2 epochs (kept small to run in reasonable time on a
single small GPU) and saves the fine-tuned model to `fine_tuned_distilbert_imdb/`. Console output
(real training loss/accuracy per epoch) is saved in `output.txt`.
