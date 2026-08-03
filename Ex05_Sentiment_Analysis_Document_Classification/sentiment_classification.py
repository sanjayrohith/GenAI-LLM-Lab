"""
Ex. No: 5 - Sentiment Analysis and Document Classification Using
Foundation Models

Performs sentiment analysis with a foundation model fine-tuned on SST-2, and
zero-shot multi-class document classification with BART-large-MNLI (which
reformulates classification as a Natural Language Inference problem).
"""

from transformers import pipeline


def main():
    # ---------- Sentiment Analysis ----------
    sentiment_analyzer = pipeline("sentiment-analysis")

    reviews = [
        "The new smartphone has an amazing camera and battery life!",
        "The delivery was late and the packaging was damaged.",
    ]

    for review in reviews:
        result = sentiment_analyzer(review)[0]
        print(f"Review: {review}\n -> {result['label']} ({round(result['score'], 3)})\n")

    # ---------- Document Classification (Zero-Shot) ----------
    classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

    document = "The central bank raised interest rates to control rising inflation."
    candidate_labels = ["Politics", "Economy", "Sports", "Technology"]

    classification = classifier(document, candidate_labels)
    print("Document:", document)
    for label, score in zip(classification["labels"], classification["scores"]):
        print(f"{label}: {round(score, 3)}")


if __name__ == "__main__":
    main()
