# Ex. No. 5 — Sentiment Analysis and Document Classification Using Foundation Models

## Aim
To perform sentiment analysis and multi-class document classification using pre-trained
foundation models.

## Objective
To understand how foundation models fine-tuned for classification tasks, and zero-shot
classification models based on natural language inference, can be applied to categorise text
without task-specific training.

## Software Requirements
- Python 3.9+
- Hugging Face `transformers`
- Pre-trained models: `distilbert-base-uncased-finetuned-sst-2-english` (sentiment),
  `facebook/bart-large-mnli` (zero-shot classification)

## Theory
Sentiment analysis classifies text according to the emotional tone expressed (e.g.
Positive/Negative). Foundation models fine-tuned on labelled sentiment datasets such as SST-2
attach a classification head on top of a pre-trained transformer encoder to predict sentiment
labels with associated confidence scores. Document classification assigns a document to one or
more predefined categories. Zero-shot classification models (e.g. BART-large-MNLI) reformulate
classification as a Natural Language Inference (NLI) problem — the document is treated as a
"premise" and each candidate label is turned into a "hypothesis" (e.g. "This text is about
{label}"); the model outputs the entailment probability for every label, enabling classification
into arbitrary, previously unseen categories without any additional training.

## Algorithm
1. Load the sentiment-analysis pipeline with a fine-tuned foundation model.
2. Pass sample review sentences to the pipeline and record sentiment + score.
3. Load the zero-shot-classification pipeline with BART-large-MNLI.
4. Define a document and a list of candidate category labels.
5. Run zero-shot classification to obtain the probability for each label.
6. Display sentiment results and the top predicted document category.

## How to Run
```bash
pip install -r requirements.txt
python sentiment_classification.py
```

Output of the last run is saved in `output.txt`.
