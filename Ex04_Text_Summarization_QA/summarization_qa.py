"""
Ex. No: 4 - Text Summarization and Question-Answering System Using
Large Language Models

Builds an abstractive text-summarization pipeline (BART encoder-decoder) and
an extractive question-answering pipeline (DistilBERT fine-tuned on SQuAD).
"""

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForQuestionAnswering,
)


def main():
    # ---------- Text Summarization (BART encoder-decoder) ----------
    sum_tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
    sum_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")

    article = """Generative AI refers to a class of artificial intelligence models capable of
producing new content such as text, images, audio, and video. Large Language Models (LLMs)
such as GPT and LLaMA are trained on massive text corpora and can perform a wide range of
natural language tasks including translation, summarization, and question answering. These
models are increasingly being deployed in industry applications ranging from customer support
to software development, transforming how humans interact with machines."""

    inputs = sum_tokenizer(article, return_tensors="pt", truncation=True, max_length=1024)
    summary_ids = sum_model.generate(
        **inputs, max_length=45, min_length=20, do_sample=False
    )
    summary_text = sum_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    print("Summary:\n", summary_text)

    # ---------- Question Answering (DistilBERT encoder, extractive) ----------
    qa_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-cased-distilled-squad")
    qa_model = AutoModelForQuestionAnswering.from_pretrained(
        "distilbert-base-cased-distilled-squad"
    )

    context = article
    question = "What are Large Language Models trained on?"

    qa_inputs = qa_tokenizer(question, context, return_tensors="pt")
    with torch.no_grad():
        outputs = qa_model(**qa_inputs)

    start = torch.argmax(outputs.start_logits)
    end = torch.argmax(outputs.end_logits) + 1
    answer = qa_tokenizer.decode(qa_inputs["input_ids"][0][start:end], skip_special_tokens=True)

    start_prob = F.softmax(outputs.start_logits, dim=-1)[0, start].item()
    end_prob = F.softmax(outputs.end_logits, dim=-1)[0, end - 1].item()
    score = start_prob * end_prob

    print("\nQuestion:", question)
    print("Answer:", answer, "| Confidence:", round(score, 3))


if __name__ == "__main__":
    main()
